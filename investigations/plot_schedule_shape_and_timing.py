"""Plots for the schedule-shape sweep and the warm/cold/grouped-scan timing follow-up (per user
critique on the original Item 0 / Track A §6.1 session)."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/track_a_schedule_shape.json") as f:
    sched_data = json.load(f)
rows = sched_data["rows"]

fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
shapes = ["cfl_proportional", "reverse_increasing", "flat"]
colors = {"cfl_proportional": "#2a6f97", "reverse_increasing": "#c1440e", "flat": "#5a8f29"}
x = onp.arange(len(shapes))
w = 0.35

ax = axes[0]
for gs, dx_off, hatch in [(False, -w / 2, None), (True, w / 2, "//")]:
    vals = [next(r for r in rows if r["shape"] == s and r["growth_scaled"] == gs)["max_1mr_full"]
           for s in shapes]
    label = "growth-scaled" if gs else "recycling-only"
    ax.bar(x + dx_off, vals, width=w, label=label,
          color=[colors[s] for s in shapes], hatch=hatch, edgecolor="black", linewidth=0.6)
ax.set_yscale("log")
ax.set_xticks(x)
ax.set_xticklabels(["CFL-\nproportional", "reverse\n(increasing)", "flat"])
ax.set_ylabel(r"max$(1-r)$, $k \leq k_{\rm Nyq}$")
ax.set_title("Accuracy vs schedule SHAPE\n(same real total ≈ 1527-1530 passes)")
ax.legend(fontsize=8)

ax = axes[1]
padded = [next(r for r in rows if r["shape"] == s)["padded_total"] for s in shapes]
real = [next(r for r in rows if r["shape"] == s)["real_total"] for s in shapes]
ax.bar(x - w / 2, real, width=w, label="real total passes", color="#8c8c8c")
ax.bar(x + w / 2, padded, width=w, label="padded total (lax.scan cost)", color="#333333")
ax.set_xticks(x)
ax.set_xticklabels(["CFL-\nproportional", "reverse\n(increasing)", "flat"])
ax.set_ylabel("substep passes")
ax.set_title("Real vs lax.scan-padded cost per shape")
ax.legend(fontsize=8)

fig.suptitle("Track A: schedule-SHAPE sweep at fixed real budget (res_pm=192, N_p=6)", y=1.03)
fig.tight_layout()
fig.savefig("/global/u1/c/cjacobus/LocalPM/results/moving_mesh/track_a_schedule_shape.png",
           dpi=140, bbox_inches="tight")
print("saved track_a_schedule_shape.png")

# --- timing comparison: original / single-group scan / grouped scan, cold vs warm ---
fig2, ax2 = plt.subplots(figsize=(6.5, 4.6))
methods = ["original\n(eager)", "single-group\nscan", "grouped scan\n(2 groups)"]
cold = [7.50, 7.05, 3.63]
warm = [6.02, 1.32, 0.86]
xx = onp.arange(len(methods))
ax2.bar(xx - w / 2, cold, width=w, label="cold (incl. compile)", color="#8c8c8c")
ax2.bar(xx + w / 2, warm, width=w, label="warm (repeat call)", color="#2a6f97")
for i, (c, wv) in enumerate(zip(cold, warm)):
    ax2.text(i - w / 2, c + 0.1, f"{c:.2f}s", ha="center", fontsize=8)
    ax2.text(i + w / 2, wv + 0.1, f"{wv:.2f}s", ha="center", fontsize=8)
ax2.set_xticks(xx)
ax2.set_xticklabels(methods)
ax2.set_ylabel("wall time (s), 6 BullFrog steps, res_pm=192")
ax2.set_title("Cold vs warm timing: eager, single-group scan, grouped scan")
ax2.legend(fontsize=9)
fig2.tight_layout()
fig2.savefig("/global/u1/c/cjacobus/LocalPM/results/moving_mesh/item0_warmcold_grouped_timing.png",
            dpi=140, bbox_inches="tight")
print("saved item0_warmcold_grouped_timing.png")
