"""SAMPLING_RESULTS 9.44: HEFT on held-out Abacus boxes at the TRUE phases: Omega_m vs k_max, mean-1 field (c_1 = 1).
    python plot_abacus_heft_fixed.py  ->  figures/abacus_heft_fixed.png    (reads results/abacus_heft_fixed_a1.0177.json)"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

R = json.load(open("/global/u1/c/cjacobus/LocalPM/results/abacus_heft_fixed_a1.0177.json"))
KM = ["0.1", "0.15", "0.2", "0.3", "0.4"]; T = R["om_true"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK})
S = [("field, coefficients held", lambda v: v["field_held"], "#2a78d6"), ("field, marginalised (physical prior)", lambda v: v["field_marg"], "#eb6834"),
     ("P(k), coefficients held", lambda v: v["pk"]["held"], "#1baf7a"), ("P(k), free (physical prior)", lambda v: v["pk"]["free"], "#eda100")]
fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
for ax, (h, lab) in zip(axs, (("sat", "sat HOD (f_sat 0.28)"), ("bgs", "bgs HOD (f_sat 0.07)"))):
    ax.axhline(T, color=INK, lw=1, ls=":")
    for j, (name, f, col) in enumerate(S):
        m, e = [], []
        for km in KM:
            rows = R["hods"][h]["rows"][f"{km}_mean1"]; a = np.array([f(rows[b])[0] for b in R["test"]])
            m.append(a.mean()); e.append(a.std(ddof=1) / np.sqrt(len(a)))
        x = np.arange(len(KM)) + (j - 1.5) * 0.09
        ax.errorbar(x, m, yerr=e, fmt="-o", ms=5, lw=2, color=col, mec="white", mew=0.6, label=name)
    ax.set_xticks(range(len(KM))); ax.set_xticklabels(KM); ax.set_xlabel(r"$k_{\max}$ (h/Mpc); coefficients calibrated at k $\leq$ 0.2"); ax.set_title(lab)
    ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
axs[0].set_ylabel(r"$\Omega_m$, mean of 7 held-out boxes"); axs[1].legend(loc="lower left", fontsize=8.5)
fig.suptitle("HEFT on AbacusSummit at the true phases (dotted: truth 0.3152; bars: error on the mean)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig("/global/u1/c/cjacobus/LocalPM/figures/abacus_heft_fixed.png", dpi=140, facecolor="white")
