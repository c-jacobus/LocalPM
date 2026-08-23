"""Plot: MOVING_MESH_IMPLEMENTATION.md Item 0 -- compiled memory (temp_size_in_bytes) for the
original (unrolled) vs scan-based BullFrog loop, across res_pm in {192,384,768}, plus the 40GB A100
card limit for reference. Data from `run_no_split_scan_memory.py`'s own printed measurements.
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as onp

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

res_pm = [192, 384, 768]
temp_orig = [6.881, 8.523, 41.751]
temp_scan = [2.665, 6.560, 36.641]
GPU_LIMIT_GB = 40.0

fig, ax = plt.subplots(figsize=(6.5, 4.5))
x = onp.arange(len(res_pm))
w = 0.35
b1 = ax.bar(x - w / 2, temp_orig, width=w, label="original (unrolled Python for)", color="#8c8c8c")
b2 = ax.bar(x + w / 2, temp_scan, width=w, label="scan-based (Item 0)", color="#2a6f97")
ax.axhline(GPU_LIMIT_GB, color="crimson", ls="--", lw=1.2, label="40 GB A100 card limit")

for bars, vals in [(b1, temp_orig), (b2, temp_scan)]:
    for rect, v in zip(bars, vals):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.8, f"{v:.1f}", ha="center", fontsize=9)

ax.set_xticks(x)
ax.set_xticklabels([f"res_pm={r}" for r in res_pm])
ax.set_ylabel("compiled temp memory (GB)")
ax.set_title("BullFrog loop: compiled memory, unrolled vs scan\n(res_particle=256, N_p=6, fiducial cosmology)")
ax.legend(fontsize=9, loc="upper left")
ax.set_ylim(0, 48)
fig.tight_layout()
out_path = "/global/u1/c/cjacobus/LocalPM/results/moving_mesh/item0_scan_memory.png"
fig.savefig(out_path, dpi=140)
print(f"saved {out_path}")
