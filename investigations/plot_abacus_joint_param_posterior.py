"""Figures for the joint (field, b1, noise_std) posterior chain
(`abacus_joint_param_posterior.py`), per explicit user request: (1) a corner plot in parameter
space (b1 vs noise_std -- the only two free scalar parameters this chain sampled); (2)
reconstructed P(k) and r(k) ratios, log-k axis (this session's own established convention); (3)
side-by-side late-time density fields (forward-evolved posterior-mean IC vs Abacus's true matter
field).
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
CACHE_DIR = Path("/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres")
BURN_FRAC = 0.3


def main():
    with open(RESULTS_DIR / "abacus_joint_param_posterior.json") as f:
        result = json.load(f)
    chain = onp.load(CACHE_DIR / "joint_param_posterior_chain.npz")

    b1_chain = onp.asarray(chain["b1_chain"], dtype=onp.float64)
    noise_chain = onp.asarray(chain["noise_chain"], dtype=onp.float64)
    n_sweeps = len(b1_chain)
    n0 = int(BURN_FRAC * n_sweeps)
    b1_post = b1_chain[n0:]
    noise_post = noise_chain[n0:]

    # --- Figure 1: corner plot (b1, noise_std), post-burn-in samples ---
    fig1 = plt.figure(figsize=(7, 7))
    gs = fig1.add_gridspec(2, 2, width_ratios=[3, 1], height_ratios=[1, 3], hspace=0.05, wspace=0.05)
    ax_top = fig1.add_subplot(gs[0, 0])
    ax_joint = fig1.add_subplot(gs[1, 0])
    ax_right = fig1.add_subplot(gs[1, 1])

    ax_top.hist(b1_post, bins=40, color="#2a6f97", alpha=0.8)
    ax_top.axvline(result["b1_mean"], color="#c1440e", lw=1.2, ls="--")
    ax_top.set_xticks([])
    ax_top.set_yticks([])
    ax_top.set_title(f"Joint (b1, noise_std) posterior -- {n_sweeps - n0} post-burn-in samples "
                     f"(thinned)")

    ax_joint.hist2d(b1_post, noise_post, bins=40, cmap="viridis")
    ax_joint.axvline(result["b1_mean"], color="white", lw=0.8, ls="--", alpha=0.7)
    ax_joint.axhline(result["noise_mean"], color="white", lw=0.8, ls="--", alpha=0.7)
    ax_joint.set_xlabel(r"$b_1$")
    ax_joint.set_ylabel(r"$\sigma_{\rm noise}$")

    ax_right.hist(noise_post, bins=40, orientation="horizontal", color="#2a6f97", alpha=0.8)
    ax_right.axhline(result["noise_mean"], color="#c1440e", lw=1.2, ls="--")
    ax_right.set_xticks([])
    ax_right.set_yticks([])

    fig1.text(0.02, 0.02,
              f"b1 = {result['b1_mean']:.4f} +/- {result['b1_std']:.4f}  "
              f"(prior mean 0.7401)\n"
              f"noise_std = {result['noise_mean']:.4f} +/- {result['noise_std_of_posterior']:.4f}  "
              f"(prior mean 0.1583, measured-total-noise point estimate)\n"
              f"field accept={result['acc_field']:.3f}  param accept={result['acc_param']:.3f}  "
              f"n_sweeps={n_sweeps}",
              fontsize=8, va="bottom")
    out1 = RESULTS_DIR / "abacus_joint_param_posterior_corner.png"
    fig1.savefig(out1, dpi=140, bbox_inches="tight")
    print(f"saved {out1}", flush=True)

    # --- Figure 2: P(k) ratio and r(k), log-k, IC-level and late-time ---
    k_c = onp.asarray(result["k_centers"])
    P_true = onp.asarray(result["P_true"])
    P_post = onp.asarray(result["P_postmean"])
    r_ic = onp.asarray(result["r_k_final"])
    k_late = onp.asarray(result["k_late"])
    P_late_true = onp.asarray(result["P_late_true"])
    P_late_pred = onp.asarray(result["P_late_pred"])
    r_late = onp.asarray(result["r_late"])

    valid_ic = k_c > 0
    valid_late = k_late > 0
    P_ratio_ic = onp.where(P_true > 0, P_post / P_true, onp.nan)
    P_ratio_late = onp.where(P_late_true > 0, P_late_pred / P_late_true, onp.nan)

    fig2, axes = plt.subplots(2, 2, figsize=(13, 9), sharex="col")
    axes[0, 0].plot(k_c[valid_ic], P_ratio_ic[valid_ic], "o-", ms=4, color="#2a6f97")
    axes[0, 0].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[0, 0].set_xscale("log")
    axes[0, 0].set_ylabel(r"$P_{\rm post}/P_{\rm true}$")
    axes[0, 0].set_title("IC level (delta_ini)")

    axes[1, 0].plot(k_c[valid_ic], r_ic[valid_ic], "o-", ms=4, color="#c1440e")
    axes[1, 0].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[1, 0].axhline(0.0, color="gray", lw=0.5, ls=":")
    axes[1, 0].axhspan(0.99, 1.01, color="gray", alpha=0.12)
    axes[1, 0].set_xscale("log")
    axes[1, 0].set_xlabel("k [h/Mpc] (log scale)")
    axes[1, 0].set_ylabel(r"$r(k)$")

    axes[0, 1].plot(k_late[valid_late], P_ratio_late[valid_late], "o-", ms=4, color="#2a6f97")
    axes[0, 1].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[0, 1].set_xscale("log")
    axes[0, 1].set_title("Late-time (forward-evolved) vs true Abacus matter field")

    axes[1, 1].plot(k_late[valid_late], r_late[valid_late], "o-", ms=4, color="#c1440e")
    axes[1, 1].axhline(1.0, color="black", lw=0.8, ls=":")
    axes[1, 1].axhline(0.0, color="gray", lw=0.5, ls=":")
    axes[1, 1].axhspan(0.99, 1.01, color="gray", alpha=0.12)
    axes[1, 1].set_xscale("log")
    axes[1, 1].set_xlabel("k [h/Mpc] (log scale)")

    fig2.suptitle(f"Joint field+parameter posterior recovery (posterior-mean field, "
                 f"b1={result['b1_mean']:.3f}, noise_std={result['noise_mean']:.3f})")
    fig2.tight_layout()
    out2 = RESULTS_DIR / "abacus_joint_param_posterior_pk_rk.png"
    fig2.savefig(out2, dpi=140, bbox_inches="tight")
    print(f"saved {out2}", flush=True)

    # --- Figure 3: side-by-side late-time density-field slices ---
    matter_true = onp.asarray(chain["matter_true"], dtype=onp.float64)
    matter_pred = onp.asarray(chain["matter_pred"], dtype=onp.float64)
    res = matter_true.shape[0]
    iz = res // 2
    slab = 2

    def slice_log(field):
        s = field[:, :, iz - slab:iz + slab].mean(axis=2)
        return onp.log10(onp.clip(1 + s, 1e-3, None))

    log_true = slice_log(matter_true)
    log_pred = slice_log(matter_pred)
    vmin, vmax = onp.percentile(onp.concatenate([log_true.ravel(), log_pred.ravel()]), [0.5, 99.5])

    fig3, axes3 = plt.subplots(1, 2, figsize=(12.5, 6), constrained_layout=True)
    im0 = axes3[0].imshow(log_pred.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes3[0].set_title("Predicted (forward-evolved posterior-mean IC)")
    im1 = axes3[1].imshow(log_true.T, origin="lower", cmap="inferno", vmin=vmin, vmax=vmax)
    axes3[1].set_title("True (Abacus, z=0.2)")
    for ax in axes3:
        ax.set_xlabel("x [grid cells]"); ax.set_ylabel("y [grid cells]")
    fig3.colorbar(im1, ax=axes3, label=r"$\log_{10}(1+\delta)$", shrink=0.8)
    fig3.suptitle(f"Late-time matter density, side by side (r(k) k-band mean="
                 f"{onp.nanmean(r_late[valid_late]):.3f})")
    out3 = RESULTS_DIR / "abacus_joint_param_posterior_density_slices.png"
    fig3.savefig(out3, dpi=140, bbox_inches="tight")
    print(f"saved {out3}", flush=True)

    print("DONE", flush=True)


if __name__ == "__main__":
    main()
