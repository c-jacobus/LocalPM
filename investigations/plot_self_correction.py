"""Plot: MOVING_MESH_IMPLEMENTATION.md §6.2 self-correction check -- injected residual (per-step
field-solve convergence) and accumulated trajectory error (warm/truncated vs exact), n_p=20,
budget_frac=0.1 (10x fewer substeps at the SAME safe deta, covering less elapsed time per step).
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/track_a_self_correction.json") as f:
    data = json.load(f)
rows = data["rows"]
steps = [r["step"] for r in rows]
resid_exact = [r["injected_residual_exact"] for r in rows]
resid_warm = [r["injected_residual_warm"] for r in rows]
acc_err = [r["accumulated_trajectory_error"] for r in rows]

fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))

ax = axes[0]
ax.semilogy(steps, resid_warm, "o-", color="#c1440e", label="injected residual (warm, 0.1x budget)")
ax.semilogy(steps, resid_exact, "s-", color="#2a6f97", label="injected residual (exact, full budget)")
ax.semilogy(steps, acc_err, "^-", color="#333333", label="accumulated trajectory error (warm vs exact)")
ax.set_xlabel("BullFrog step")
ax.set_ylabel("relative error")
ax.set_title("Per-step injected residual vs accumulated error")
ax.legend(fontsize=8, loc="center right")

ax = axes[1]
diffs = [acc_err[i] - acc_err[i - 1] for i in range(1, len(acc_err))]
ax.plot(steps[1:], diffs, "o-", color="#333333")
ax.set_xlabel("BullFrog step")
ax.set_ylabel("per-step increment of accumulated error")
ax.set_title("Does the accumulated-error GROWTH RATE saturate?\n(flat = linear growth, not the paper's own plateau)")

fig.suptitle(f"Self-correction check (§6.2): n_p={data['n_p']}, budget_frac={data['budget_frac_warm']}",
            y=1.02, fontsize=11)
fig.tight_layout()
out_path = "/global/u1/c/cjacobus/LocalPM/results/moving_mesh/track_a_self_correction.png"
fig.savefig(out_path, dpi=140, bbox_inches="tight")
print(f"saved {out_path}")
