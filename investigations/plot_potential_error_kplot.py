"""Plot: full k(k) dependence of the warm-vs-exact potential-error comparison at step 19 (n_p=20,
budget_frac=0.1) -- per user critique, checking whether the 85% max|P_ratio-1| at k<0.1 is a
few-noisy-bin artifact or a genuine broadband effect."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.size": 11, "axes.linewidth": 1.0,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
})

with open("/global/u1/c/cjacobus/LocalPM/results/p_suite/track_a_potential_error_kplot.json") as f:
    d = json.load(f)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

ax = axes[0]
ax.plot(d["k_r"], d["r_k"], "o-", color="#2a6f97", ms=3)
ax.axhline(1.0, color="black", lw=0.6, ls=":")
ax.set_xlabel("k [h/Mpc]")
ax.set_ylabel("r(k)")
ax.set_title("Phase/correlation: warm vs exact potential\n(step 19, n_p=20, budget_frac=0.1)")
ax.set_xlim(0, 0.15)

ax = axes[1]
ax.plot(d["k_t"], d["t_k"], "s-", color="#c1440e", ms=3)
ax.axhline(1.0, color="black", lw=0.6, ls=":")
ax.set_xlabel("k [h/Mpc]")
ax.set_ylabel(r"$P_{\rm ratio}(k)$")
ax.set_title("Amplitude: warm vs exact potential\n(step 19, n_p=20, budget_frac=0.1)")
ax.set_xlim(0, 0.15)

fig.suptitle("§6.2 amplitude-split follow-up: full k-resolved view (not just max-over-band)", y=1.03)
fig.tight_layout()
fig.savefig("/global/u1/c/cjacobus/LocalPM/results/moving_mesh/track_a_potential_error_kplot.png",
           dpi=140, bbox_inches="tight")
print("saved track_a_potential_error_kplot.png")
