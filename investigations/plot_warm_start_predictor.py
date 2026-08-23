"""Plot: MOVING_MESH_IMPLEMENTATION.md Track A §6.1 -- accuracy vs truncated substep-pass budget,
with and without the growth-scaled warm-start predictor (H-13), against the E4 matched-operator
monolithic reference. Data from `track_a_warm_start_predictor.py`'s own JSON output.
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/track_a_warm_start_predictor.json") as f:
    data = json.load(f)
rows = data["rows"]
e4_tol_r, e4_tol_p = data["e4_tol_r"], data["e4_tol_p"]

recyc = [r for r in rows if not r["growth_scaled"]]
grown = [r for r in rows if r["growth_scaled"]]
recyc.sort(key=lambda r: r["total_passes"])
grown.sort(key=lambda r: r["total_passes"])

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))

ax = axes[0]
ax.loglog([r["total_passes"] for r in recyc], [r["max_1mr_full"] for r in recyc],
         "o-", color="#8c8c8c", label="recycling only (current default)")
ax.loglog([r["total_passes"] for r in grown], [r["max_1mr_full"] for r in grown],
         "s-", color="#2a6f97", label="growth-scaled predictor (H-13)")
ax.axhline(e4_tol_r, color="crimson", ls="--", lw=1.2, label=f"E4 tolerance ({e4_tol_r:.0e})")
ax.axvline(3055, color="#333333", ls=":", lw=1.0, label="full CFL-required budget (3055)")
ax.set_xlabel("total substep passes (6 BullFrog steps)")
ax.set_ylabel(r"max$(1-r)$, $k \leq k_{\rm Nyq}$")
ax.set_title("Phase accuracy vs pass budget")
ax.legend(fontsize=8, loc="lower right")

ax = axes[1]
ax.loglog([r["total_passes"] for r in recyc], [r["max_pdev_full"] for r in recyc],
         "o-", color="#8c8c8c", label="recycling only (current default)")
ax.loglog([r["total_passes"] for r in grown], [r["max_pdev_full"] for r in grown],
         "s-", color="#2a6f97", label="growth-scaled predictor (H-13)")
ax.axhline(e4_tol_p, color="crimson", ls="--", lw=1.2, label=f"E4 tolerance ({e4_tol_p:.0e})")
ax.axvline(3055, color="#333333", ls=":", lw=1.0, label="full CFL-required budget (3055)")
ax.set_xlabel("total substep passes (6 BullFrog steps)")
ax.set_ylabel(r"max$|P_{\rm ratio}-1|$, $k \leq k_{\rm Nyq}$")
ax.set_title("Amplitude accuracy vs pass budget")
ax.legend(fontsize=8, loc="lower right")

fig.suptitle("Track A §6.1: warm-start predictor vs matched-operator monolithic reference\n"
            "(res_pm=192, N_p=6, fiducial cosmology)", y=1.04, fontsize=11)
fig.tight_layout()
out_path = "/global/u1/c/cjacobus/LocalPM/results/moving_mesh/track_a_warm_start_predictor.png"
fig.savefig(out_path, dpi=140, bbox_inches="tight")
print(f"saved {out_path}")
