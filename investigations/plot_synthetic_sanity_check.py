"""Same 3 convergence figures as `plot_abacus_bias_convergence.py`, generalized to run over both
trials produced by `synthetic_hmc_sanity_check.py` (no-bias, with-bias).

PRD-style formatting matches this project's own established convention (`~/KALEIDO/
end_to_end_lightcone.py`'s "PRD STYLE SETTINGS" block, reused verbatim). No discrete tracer/galaxy
catalog exists for these synthetic trials (the "bias" trial is a field-level Gaussian model, not a
point process), so no marker overlay applies here -- see `plot_abacus_bias_convergence.py` for the
real-halo-catalog overlay.
"""
import json

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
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

RESULTS_DIR = "/global/u1/c/cjacobus/LocalPM/results/p_suite"
CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/synthetic_sanity_check"


def make_figures(name, fig_label):
    with open(f"{RESULTS_DIR}/synthetic_{name}_inference.json") as f:
        res = json.load(f)
    chain = onp.load(f"{CACHE_DIR}/synthetic_{name}_chain.npz")

    delta_true = chain["delta_true"].astype(onp.float64)
    x0 = chain["x0"].astype(onp.float64)
    post_mean = chain["post_mean"].astype(onp.float64)
    matter_true = chain["matter_true"].astype(onp.float64)
    matter_pred = chain["matter_pred"].astype(onp.float64)

    n_iters = res["n_iters"]
    track_idx = onp.array(res["track_idx"])
    r_trace = onp.array(res["r_trace"])
    k_bins_trace = onp.array(res["k_bins_trace"])
    logps = onp.array(res["logps"])

    vmax = onp.percentile(onp.abs(delta_true), 99)
    sl = delta_true.shape[0] // 2

    # -----------------------------------------------------------------------
    # Figure 1: IC convergence
    # -----------------------------------------------------------------------
    k_c = onp.array(res["k_centers"])
    P_true_ic = onp.array(res["P_true"])
    P_post_ic = onp.array(res["P_postmean"])
    r_k_final = onp.array(res["r_k_final"])

    fig = plt.figure(figsize=(13, 12.5))
    gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.7, 0.7], hspace=0.45, top=0.92, bottom=0.06,
                          left=0.05, right=0.90)

    panels = [("True synthetic IC", delta_true), ("Chain start (prior draw)", x0),
             ("Posterior mean (post-burnin)", post_mean)]
    for i, (title, field) in enumerate(panels):
        ax = fig.add_subplot(gs[0, i])
        im = ax.imshow(field[sl], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        ax.set_title(title, fontsize=10)
        ax.set_xticks([]); ax.set_yticks([])
    cbar_ax = fig.add_axes([0.92, 0.63, 0.015, 0.26])
    fig.colorbar(im, cax=cbar_ax, label=r"$\delta_{\rm ini}$")

    ax = fig.add_subplot(gs[1, :])
    n_kshow = min(4, r_trace.shape[1])
    colors = plt.cm.viridis(onp.linspace(0, 0.85, n_kshow))
    for kb in range(n_kshow):
        ax.plot(track_idx, r_trace[:, kb], "-o", ms=3, color=colors[kb],
                label=f"k={k_bins_trace[kb]:.3f} h/Mpc")
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.axhline(0.0, color="gray", ls="-", lw=0.5)
    ax.set_xlabel("HMC iteration")
    ax.set_ylabel(r"$r(k)$ vs true IC")
    ax.set_title(f"IC recovery convergence trace (chain started from an independent prior draw, "
                f"r$\\approx$0; {n_iters} iterations, accept_rate={res['accept_rate']:.2f})",
                fontsize=10)
    ax.legend(fontsize=8, ncol=n_kshow)
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 0])
    ax.loglog(k_c, P_true_ic, "o-", label="True IC", color="#1f77b4")
    ax.loglog(k_c, P_post_ic, "s-", label="Posterior mean", color="#d62728")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3, which="both")

    ax = fig.add_subplot(gs[2, 1])
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.plot(k_c, P_post_ic / P_true_ic, "o-", color="#2ca02c")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm post}/P_{\rm true}$ (IC)")
    ax.grid(alpha=0.3)

    ax = fig.add_subplot(gs[2, 2])
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.plot(k_c, r_k_final, "o-", color="#9467bd")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$r(k)$ vs true IC (final)")
    ax.set_ylim(-0.05, 1.05)
    ax.grid(alpha=0.3)

    fig.suptitle(f"Figure 1 ({fig_label}): Initial-density-field recovery, synthetic comparable-"
                f"P(k) truth (RES={res['res']}, BOXSIZE={res['boxsize']:.0f} Mpc/h)", fontsize=12)
    out1 = f"{RESULTS_DIR}/synthetic_{name}_ic_convergence.png"
    fig.savefig(out1, dpi=150)
    plt.close(fig)
    print("saved", out1)

    # -----------------------------------------------------------------------
    # Figure 2: late-time density field convergence
    # -----------------------------------------------------------------------
    k_late = onp.array(res["k_late"])
    r_late = onp.array(res["r_late"])
    P_late_true = onp.array(res["P_late_true"])
    P_late_pred = onp.array(res["P_late_pred"])

    fig2, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    vmax2 = onp.percentile(onp.abs(matter_true), 99)

    ax = axes[0, 0]
    im = ax.imshow(matter_true[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower")
    ax.set_title("True (synthetic) matter field", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[0, 1]
    ax.imshow(matter_pred[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower")
    ax.set_title("Forward-evolved recovered IC", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])

    ax = axes[0, 2]
    diff = matter_pred[sl] - matter_true[sl]
    im2 = ax.imshow(diff, cmap="PuOr_r", vmin=-vmax2, vmax=vmax2, origin="lower")
    ax.set_title("Residual (pred - true)", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig2.colorbar(im2, ax=ax, shrink=0.8)

    ax = axes[1, 0]
    ax.loglog(k_late, P_late_true, "o-", label="True (synthetic)", color="#1f77b4")
    ax.loglog(k_late, P_late_pred, "s-", label="Forward-evolved recovered IC", color="#d62728")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3, which="both")

    ax = axes[1, 1]
    ax.axhline(1.0, color="gray", ls=":", lw=1)
    ax.plot(k_late, P_late_pred / P_late_true, "o-", color="#2ca02c")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm pred}/P_{\rm true}$")
    ax.grid(alpha=0.3)

    ax = axes[1, 2]
    ax.axhline(0.0, color="gray", ls=":", lw=1)
    ax.plot(k_late, r_late, "o-", color="#9467bd")
    ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$r(k)$ vs true matter field")
    ax.set_ylim(-0.05, 1.0)
    ax.grid(alpha=0.3)

    fig2.suptitle(f"Figure 2 ({fig_label}): Late-time density field, forward-evolved from the "
                 f"recovered IC vs the true (synthetic) field (after {n_iters} HMC iterations)",
                 fontsize=11)
    fig2.tight_layout(rect=[0, 0, 1, 0.94])
    out2 = f"{RESULTS_DIR}/synthetic_{name}_latetime_convergence.png"
    fig2.savefig(out2, dpi=150)
    plt.close(fig2)
    print("saved", out2)

    # -----------------------------------------------------------------------
    # Figure 3: logp trace
    # -----------------------------------------------------------------------
    fig3, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(onp.arange(len(logps)), logps, lw=1, color="#1f77b4")
    ax.axhline(res["logp_truth"], color="gray", ls="--", lw=1, label="log_post(truth)")
    ax.set_xlabel("HMC iteration")
    ax.set_ylabel("log posterior")
    ax.set_title(f"HMC chain progress toward the true field's own log-posterior value "
                f"({fig_label})", fontsize=10)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig3.tight_layout()
    out3 = f"{RESULTS_DIR}/synthetic_{name}_logpost_trace.png"
    fig3.savefig(out3, dpi=150)
    plt.close(fig3)
    print("saved", out3)


if __name__ == "__main__":
    make_figures("nobias", "no bias")
    make_figures("bias", "with bias")
