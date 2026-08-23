"""Figures for `discodj_pm_baseline_compare.py`: (1) our own sampler forward model vs DiscoDJ's
own native PM, SAME delta_true, SAME schedule -- isolates the force-discretization question alone;
(2) DiscoDJ's own native PM run on the recovered posterior-mean IC vs Abacus's real z=0.2 field --
the same comparison `abacus_latetime_convergence.png` makes, with DiscoDJ's PM substituted for ours,
to check whether the already-documented quasi-N-body deficit is specific to our own force method
(it isn't -- see RESULTS.md); (3) a 2x2 "inference vs true, with/without galaxies" figure isolating
exactly what the galaxy overlay adds, per direct user request. PRD-style formatting + real halo
bias-sample overlay, matching `plot_abacus_bias_convergence.py`'s own established convention.

`ABACUS_RES` env var selects the resolution (must match what `discodj_pm_baseline_compare.py` and
`abacus_joint_bias_inference.py` were run with); output filenames gain a `_res{RES}` suffix for
any RES != 64, so a higher-resolution rerun never clobbers the original RES=64 figures.
"""
import os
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

RES = int(os.environ.get("ABACUS_RES", 64))
_SUFFIX = "" if RES == 64 else f"_res{RES}"

RESULTS_DIR = "/global/u1/c/cjacobus/LocalPM/results/p_suite"
CACHE_DIR = "/pscratch/sd/c/cjacobus/hyppm_runs/abacus_chunked_highres"

with open(f"{RESULTS_DIR}/discodj_pm_baseline_compare{_SUFFIX}.json") as f:
    res = json.load(f)
chain = onp.load(f"{CACHE_DIR}/discodj_pm_baseline_compare{_SUFFIX}.npz")

delta_true = chain["delta_true"].astype(onp.float64)
pred_ours = chain["pred_ours"].astype(onp.float64)
pred_discodj = chain["pred_discodj"].astype(onp.float64)
pred_discodj_postmean = chain["pred_discodj_postmean"].astype(onp.float64)
matter_true = chain["matter_true"].astype(onp.float64)

boxsize = res["boxsize"]
extent = [0, boxsize, 0, boxsize]
sl = delta_true.shape[0] // 2
halo_y, halo_x, n_in_slab = build_slab_sample(res=delta_true.shape[0], boxsize=boxsize,
                                              slab_index=sl, n_sample=400)


def overlay(ax):
    ax.plot(halo_x, halo_y, "x", color="black", ms=3, mew=0.7, alpha=0.75)


# ---------------------------------------------------------------------------
# Figure 1: two PM methods, same delta_true, same schedule (isolates the force method alone)
# ---------------------------------------------------------------------------
r1 = res["delta_true_vs_discodj"]
k1, P_ours, P_discodj, r_k1 = (onp.array(r1[k]) for k in ("k", "P_a", "P_b", "r"))

fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
vmax = onp.percentile(onp.abs(pred_discodj), 99)

ax = axes[0, 0]
im = ax.imshow(pred_ours[sl], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
overlay(ax)
ax.set_title("Ours (HYP-PM hyperbolic-residual)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes[0, 1]
ax.imshow(pred_discodj[sl], cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
overlay(ax)
ax.set_title("DiscoDJ native PM", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes[0, 2]
diff = pred_ours[sl] - pred_discodj[sl]
im2 = ax.imshow(diff, cmap="PuOr_r", vmin=-vmax, vmax=vmax, origin="lower", extent=extent)
ax.set_title("Residual (ours - discodj)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])
fig.colorbar(im2, ax=ax, shrink=0.8)

ax = axes[1, 0]
ax.loglog(k1, P_ours, "o-", label="Ours", color="#1f77b4")
ax.loglog(k1, P_discodj, "s-", label="DiscoDJ native PM", color="#d62728")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes[1, 1]
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.plot(k1, P_ours / P_discodj, "o-", color="#2ca02c")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm ours}/P_{\rm discodj}$")
ax.grid(alpha=0.3)

ax = axes[1, 2]
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.plot(k1, r_k1, "o-", color="#9467bd")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$r(k)$, ours vs discodj")
ax.set_ylim(0.8, 1.02)
ax.grid(alpha=0.3)

fig.suptitle(f"Figure: two PM methods, same IC and schedule (RES={res['res']}, N_P={res['n_p']}, "
            f"a_ini={res['a_ini']:.3f}, a_end={res['a_end']})", fontsize=12)
fig.tight_layout(rect=[0, 0, 1, 0.94])
out1 = f"{RESULTS_DIR}/discodj_pm_two_methods_compare{_SUFFIX}.png"
fig.savefig(out1, dpi=150)
print("saved", out1)

# ---------------------------------------------------------------------------
# Figure 2: DiscoDJ-PM(post_mean) vs true Abacus z=0.2 field (existing single-figure style, kept)
# ---------------------------------------------------------------------------
r2 = res["discodj_postmean_vs_abacus"]
k2, P_dj_pm, P_abacus, r_k2 = (onp.array(r2[k]) for k in ("k", "P_a", "P_b", "r"))

fig2, axes2 = plt.subplots(2, 3, figsize=(13, 7.5))
vmax2 = onp.percentile(onp.abs(matter_true), 99)

ax = axes2[0, 0]
im = ax.imshow(matter_true[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower",
               extent=extent)
overlay(ax)
ax.set_title("True Abacus matter field (z=0.2)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes2[0, 1]
ax.imshow(pred_discodj_postmean[sl], cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower",
         extent=extent)
overlay(ax)
ax.set_title("DiscoDJ native PM (recovered IC)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])

ax = axes2[0, 2]
diff2 = pred_discodj_postmean[sl] - matter_true[sl]
im2b = ax.imshow(diff2, cmap="PuOr_r", vmin=-vmax2, vmax=vmax2, origin="lower", extent=extent)
ax.set_title("Residual (discodj_pm - true)", fontsize=10)
ax.set_xticks([]); ax.set_yticks([])
fig2.colorbar(im2b, ax=ax, shrink=0.8)

ax = axes2[1, 0]
ax.loglog(k2, P_abacus, "o-", label="True Abacus", color="#1f77b4")
ax.loglog(k2, P_dj_pm, "s-", label="DiscoDJ native PM (recovered)", color="#d62728")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel("P(k)")
ax.legend(fontsize=9)
ax.grid(alpha=0.3, which="both")

ax = axes2[1, 1]
ax.axhline(1.0, color="gray", ls=":", lw=1)
ax.plot(k2, P_dj_pm / P_abacus, "o-", color="#2ca02c")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$P_{\rm discodj\_pm}/P_{\rm true}$")
ax.grid(alpha=0.3)

ax = axes2[1, 2]
ax.axhline(0.0, color="gray", ls=":", lw=1)
ax.plot(k2, r_k2, "o-", color="#9467bd")
ax.set_xlabel("k [h/Mpc]"); ax.set_ylabel(r"$r(k)$ vs true matter field")
ax.set_ylim(-0.05, 1.0)
ax.grid(alpha=0.3)

fig2.suptitle(f"Figure: DiscoDJ native PM (from recovered IC) vs true Abacus field "
             f"(RES={res['res']})", fontsize=12)
fig2.tight_layout(rect=[0, 0, 1, 0.94])
out2 = f"{RESULTS_DIR}/discodj_pm_recovered_vs_true{_SUFFIX}.png"
fig2.savefig(out2, dpi=150)
print("saved", out2)

# ---------------------------------------------------------------------------
# Figure 3 (NEW, per direct user request): 2x2 -- inference / true, with / without galaxies.
# Isolates exactly what the marker overlay adds, and gives a clean look at whether the halo
# sample traces real structure once resolution is high enough to show it clearly.
# ---------------------------------------------------------------------------
fig3, axes3 = plt.subplots(2, 2, figsize=(11, 11))

panels = [
    (axes3[0, 0], pred_discodj_postmean[sl], "Inference (DiscoDJ PM, recovered IC)", False),
    (axes3[0, 1], pred_discodj_postmean[sl], "Inference + galaxies", True),
    (axes3[1, 0], matter_true[sl], "True Abacus matter field (z=0.2)", False),
    (axes3[1, 1], matter_true[sl], "True field + galaxies", True),
]
for ax, field, title, with_gal in panels:
    ax.imshow(field, cmap="RdBu_r", vmin=-vmax2, vmax=vmax2, origin="lower", extent=extent)
    if with_gal:
        overlay(ax)
    ax.set_title(title, fontsize=12)
    ax.set_xticks([]); ax.set_yticks([])

fig3.suptitle(f"Inference vs true density field, with/without galaxies (RES={res['res']}, "
             f"{halo_y.shape[0]} of {n_in_slab} halos shown)", fontsize=13)
fig3.tight_layout(rect=[0, 0, 1, 0.95])
out3 = f"{RESULTS_DIR}/discodj_pm_inference_vs_true_2x2{_SUFFIX}.png"
fig3.savefig(out3, dpi=150)
print("saved", out3)
