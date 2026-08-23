"""Figures for `resolution_sweep_1gpc.py`: (1) spectral ratios (r(k), P_ratio(k)) overlaid across
all resolutions in the sweep, labeled by resolution, to see whether high-k fidelity improves
monotonically with resolution; (2) density-field slices side by side for the whole resolution
family (our own assembled reconstruction on top, the matching real-Abacus ground truth below),
same physical mid-plane (z=500 Mpc/h) at every resolution."""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.cm as cm

CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/resolution_sweep_1gpc")
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")

RES_LIST = [128, 256, 512, 1024]
COLORS = {128: "#1f77b4", 256: "#2ca02c", 512: "#ff7f0e", 1024: "#d62728"}


def load_results():
    out = {}
    for res in RES_LIST:
        p = CACHE_DIR / f"result_res{res}.npz"
        if p.exists():
            out[res] = dict(onp.load(p))
        else:
            print(f"WARNING: {p} missing, skipping res={res}")
    return out


def plot_overlay(results):
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    for res, d in results.items():
        k, r_k, p_ratio, p_a, p_gt = d["k"], d["r_k"], d["p_ratio"], d["p_a"], d["p_gt"]
        c = COLORS[res]
        n_bins = len(k)
        axes[0].loglog(k, p_a, color=c, ls="-", lw=1.6, label=f"res={res} (assembled)")
        axes[0].loglog(k, p_gt, color=c, ls="--", lw=1.0, alpha=0.6)
        axes[1].semilogx(k, r_k, "o-", color=c, ms=3, lw=1.4, label=f"res={res}")
        axes[2].semilogx(k, p_ratio, "o-", color=c, ms=3, lw=1.4, label=f"res={res}")

    axes[0].set_xlabel("k [h/Mpc]"); axes[0].set_ylabel("P(k)")
    axes[0].set_title("P(k): assembled (solid) vs real-Abacus ground truth (dashed)")
    axes[0].legend(fontsize=8)

    axes[1].axhline(1.0, color="gray", ls=":", lw=1)
    axes[1].set_xlabel("k [h/Mpc]"); axes[1].set_ylabel("r(k)")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("cross-correlation r(k) vs ground truth")
    axes[1].axvline(0.1, color="k", ls=":", lw=0.8)
    axes[1].legend(fontsize=8)

    axes[2].axhline(1.0, color="gray", ls=":", lw=1)
    axes[2].set_xlabel("k [h/Mpc]"); axes[2].set_ylabel("P_assembled / P_ground_truth")
    axes[2].set_title("power ratio vs ground truth")
    axes[2].axvline(0.1, color="k", ls=":", lw=0.8)
    axes[2].legend(fontsize=8)

    fig.suptitle("HYP-PM standard non-periodic buffer/2LPT-ghost mechanism: 1 Gpc/h core, "
                 "resolution sweep vs real AbacusSummit_base_c000_ph000 (z=0.2)")
    fig.tight_layout()
    out = RESULTS_DIR / "resolution_sweep_1gpc_spectral_overlay.png"
    fig.savefig(out, dpi=140)
    print(f"saved {out}")


def plot_slices(results):
    n = len(results)
    fig, axes = plt.subplots(2, n, figsize=(3.6 * n, 7.4))
    if n == 1:
        axes = axes.reshape(2, 1)

    # shared color scale across the whole family, from the finest-resolution ground truth's own
    # percentile range (comparable dynamic range at every panel; genuinely coarser resolutions
    # will look visibly smoother/blockier, which is the point of this figure)
    ref_res = max(results.keys())
    vmax = onp.percentile(onp.abs(results[ref_res]["delta_gt"]), 99)
    vmin = -vmax

    for col, res in enumerate(sorted(results.keys())):
        d = results[res]
        delta_a = onp.asarray(d["delta_assembled"])
        delta_g = onp.asarray(d["delta_gt"])
        z_idx = res // 2  # mid-plane, z=500 Mpc/h at every resolution (core spans [0,1000) Mpc/h)

        im = axes[0, col].imshow(delta_a[:, :, z_idx], origin="lower", cmap="RdBu_r",
                                 vmin=vmin, vmax=vmax)
        axes[0, col].set_title(f"res={res} (assembled)\nn_part={int(d['n_part']):,}", fontsize=10)
        axes[1, col].imshow(delta_g[:, :, z_idx], origin="lower", cmap="RdBu_r",
                            vmin=vmin, vmax=vmax)
        axes[1, col].set_title("ground truth (real Abacus)", fontsize=10)
        for row in range(2):
            axes[row, col].set_xticks([]); axes[row, col].set_yticks([])

    axes[0, 0].set_ylabel("HYP-PM (assembled)", fontsize=11)
    axes[1, 0].set_ylabel("real Abacus (ground truth)", fontsize=11)
    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.02, pad=0.01)
    cbar.set_label(r"$\delta$")
    fig.suptitle("Density slice, z=500 Mpc/h mid-plane, 1 Gpc/h core -- resolution family "
                "(shared color scale)")
    out = RESULTS_DIR / "resolution_sweep_1gpc_slices.png"
    fig.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved {out}")


def main():
    results = load_results()
    if not results:
        print("no results found, nothing to plot")
        return
    print(f"loaded {sorted(results.keys())}")
    for res, d in results.items():
        k, r_k, p_ratio = d["k"], d["r_k"], d["p_ratio"]
        m01 = k <= 0.1
        m_half_nyq = k <= (onp.pi * res / 1000.0) / 2  # k_Nyquist/2 for this resolution's own mesh
        print(f"res={res}: k<=0.1 mean r={onp.mean(r_k[m01]):.4f} mean P_ratio="
             f"{onp.mean(p_ratio[m01]):.4f} | k<=k_Nyq/2 mean r={onp.mean(r_k[m_half_nyq]):.4f} "
             f"mean P_ratio={onp.mean(p_ratio[m_half_nyq]):.4f}")
    plot_overlay(results)
    plot_slices(results)
    print("DONE")


if __name__ == "__main__":
    main()
