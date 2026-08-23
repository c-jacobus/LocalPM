"""Convergence figures for the bias-layer field-recovery test (`abacus_joint_bias_inference.py`):
(1) IC convergence -- 2D slices (true / start / recovered) + r(k)-vs-iteration trace;
(2) late-time density field convergence -- forward-evolved recovered field vs Abacus's own true
z=0.2 matter field, 2D slices + P(k)/r(k), with the real halo bias-sample positions (a random
3000-object subsample of the ~6.05e6 halos in the same slab, `abacus_halo_slab_sample.py`)
overlaid as black x's on the true/fitted panels per direct user request.

PRD-style formatting (`plt.rcParams`, serif/Times fonts, inward ticks, black axes) matches this
project's own established convention for publication-style figures (`~/KALEIDO/
end_to_end_lightcone.py`'s "PRD STYLE SETTINGS" block, reused verbatim -- not re-derived).
"""
import json

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from abacus_halo_slab_sample import build_slab_sample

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
CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres"

with open(f"{RESULTS_DIR}/abacus_joint_bias_inference.json") as f:
    res = json.load(f)
chain = onp.load(f"{CACHE_DIR}/joint_bias_chain.npz")

xs = chain["xs"].astype(onp.float64)
delta_true = chain["delta_true"].astype(onp.float64)
x0 = chain["x0"].astype(onp.float64)
post_mean = chain["post_mean"].astype(onp.float64)
matter_true = chain["matter_true"].astype(onp.float64)
matter_pred = chain["matter_pred"].astype(onp.float64)

n_iters = res["n_iters"]
track_idx = onp.array(res["track_idx"])
r_trace = onp.array(res["r_trace"])  # (n_tracked, n_kbins)
k_bins_trace = onp.array(res["k_bins_trace"])
logps = onp.array(res["logps"])

vmax = onp.percentile(onp.abs(delta_true), 99)
sl = delta_true.shape[0] // 2

# ---------------------------------------------------------------------------
# Figure 1: IC convergence
# ---------------------------------------------------------------------------
k_c_ic = onp.array(res["k_centers"])
P_true_ic = onp.array(res["P_true"])
P_post_ic = onp.array(res["P_postmean"])
r_k_final = onp.array(res["r_k_final"])

fig = plt.figure(figsize=(13, 12.5))
gs = fig.add_gridspec(3, 3, height_ratios=[1, 0.7, 0.7], hspace=0.45, top=0.92, bottom=0.06,
                      left=0.05, right=0.90)

panels = [("True Abacus IC", delta_true), ("Chain start (prior draw)", x0),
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
ax.loglog(k_c_ic, P_true_ic, "o-", label="True IC", color="#1f77b4")
ax.loglog(k_c_ic, P_post_ic, "s-", label="Posterior mean", color="#d62728")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
ax.legend(fontsize=8)
ax.grid(alpha=0.3, which="both")

ax = fig.add_subplot(gs[2, 1])
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.plot(k_c_ic, P_post_ic / P_true_ic, "o-", color="#2ca02c")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm post}/P_{\rm true}$ (IC)")
ax.grid(alpha=0.3)

ax = fig.add_subplot(gs[2, 2])
ax.axhline(0.0, color="gray", ls=":", lw=1)
ax.plot(k_c_ic, r_k_final, "o-", color="#9467bd")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$r(k)$ vs true IC (final)")
ax.set_ylim(-0.05, 1.05)
ax.grid(alpha=0.3)

fig.suptitle("Figure 1: Initial-density-field recovery, real Abacus IC "
            f"(RES={res['res']}, BOXSIZE={res['boxsize']:.0f} Mpc/h)", fontsize=12)
out1 = f"{RESULTS_DIR}/abacus_ic_convergence.png"
fig.savefig(out1, dpi=150)
print("saved", out1)

# ---------------------------------------------------------------------------
# Figure 2: late-time density field convergence
# ---------------------------------------------------------------------------
k_late = onp.array(res["k_late"])
r_late = onp.array(res["r_late"])
P_late_true = onp.array(res["P_late_true"])
P_late_pred = onp.array(res["P_late_pred"])

fig2, axes = plt.subplots(2, 3, figsize=(13, 7.5))
vmax2 = onp.percentile(onp.abs(matter_true), 99)
boxsize = res["boxsize"]
extent = [0, boxsize, 0, boxsize]

# Real halo bias-sample positions in the SAME slab this figure slices at (mesh axis 0, index
# `sl`) -- a random 3000-object subsample of the ~6e6 halos actually there, for a legible overlay
# (plotting all of them would saturate the panel solid black). Axis convention: mesh axis 1 -> the
# image's vertical (row) axis, axis 2 -> horizontal (column) axis, matching `imshow(field[sl],
# origin="lower")` exactly (see `abacus_halo_slab_sample.py`'s own docstring for the derivation).
halo_y, halo_x, n_in_slab = build_slab_sample(res=matter_true.shape[0], boxsize=boxsize,
                                              slab_index=sl, n_sample=400)
print(f"overlaying {halo_y.shape[0]} of {n_in_slab} halos in the slab", flush=True)

ax = axes[0, 0]
im = ax.imshow(matter_true[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower",
               extent=extent)
ax.plot(halo_x, halo_y, "x", color="black", ms=3, mew=0.7, alpha=0.75)
ax.set_title("True Abacus matter field (z=0.2)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes[0, 1]
ax.imshow(matter_pred[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower", extent=extent)
ax.plot(halo_x, halo_y, "x", color="black", ms=3, mew=0.7, alpha=0.75)
ax.set_title("Forward-evolved recovered IC", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes[0, 2]
diff = matter_pred[sl] - matter_true[sl]
im2 = ax.imshow(diff, cmap="PuOr_r", vmin=-vmax2, vmax=vmax2, origin="lower", extent=extent)
ax.set_title("Residual (pred - true)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])
fig2.colorbar(im2, ax=ax, shrink=0.8)

ax = axes[1, 0]
ax.loglog(k_late, P_late_true, "o-", label="True Abacus", color="#1f77b4")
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

fig2.suptitle(f"Figure 2: Late-time (z=0.2) density field vs Abacus's true field "
             f"({n_iters} HMC iterations)", fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.94])
out2 = f"{RESULTS_DIR}/abacus_latetime_convergence.png"
fig2.savefig(out2, dpi=150)
print("saved", out2)

# ---------------------------------------------------------------------------
# Figure 3: logp trace (overall chain progress)
# ---------------------------------------------------------------------------
fig3, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(onp.arange(len(logps)), logps, lw=1, color="#1f77b4")
ax.axhline(-6192421.9, color="gray", ls="--", lw=1, label="log_post(truth)")
ax.set_xlabel("HMC iteration")
ax.set_ylabel("log posterior")
ax.set_title("HMC chain progress toward the true field's own log-posterior value")
ax.legend(fontsize=9)
ax.grid(alpha=0.3)
fig3.tight_layout()
out3 = f"{RESULTS_DIR}/abacus_logpost_trace.png"
fig3.savefig(out3, dpi=150)
print("saved", out3)
