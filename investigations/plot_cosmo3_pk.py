"""SAMPLING_RESULTS 9.47: (Omega_m, sigma_8, h) from HEFT P(k) with the phases marginalised, 7 held-out Abacus boxes vs 8 self-mocks.
    python plot_cosmo3_pk.py  ->  figures/cosmo3_pk.png    (reads results/cosmo3_pk_<target>_<held|free>_k<kmax>.json)"""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/global/u1/c/cjacobus/LocalPM/results"; TE = ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]; MK = [f"m{k}" for k in range(8)]
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"; COL = {"Abacus": "#2a78d6", "self-mocks": "#eb6834"}
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK})
ROWS = [("held", "0.2"), ("held", "0.3"), ("free", "0.2"), ("free", "0.3")]
PAR = [("Om", r"$\Omega_m$", 0.31522, (0.15, 0.50)), ("s8", r"$\sigma_8$", 0.8079, (0.68, 0.95)), ("h", r"$h$", 0.6736, (0.55, 0.85))]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True)
for ax, (p, lab, tr, box) in zip(axs, PAR):
    ax.axvline(tr, color=INK, lw=1, ls=":")
    for i, (fr, kc) in enumerate(ROWS):
        for off, (nm, B) in ((0.14, ("Abacus", TE)), (-0.14, ("self-mocks", MK))):
            R = [json.load(open(f"{RES}/cosmo3_pk_{b}_{fr}_k{kc}.json")) for b in B]; m = np.array([r[p][0] for r in R]); s = np.array([r[p][1] for r in R])
            ax.errorbar(m.mean(), i + off, xerr=s.mean(), fmt="none", ecolor=COL[nm], elinewidth=1, alpha=0.45)
            ax.errorbar(m.mean(), i + off, xerr=m.std(ddof=1) / np.sqrt(len(m)), fmt="o", ms=5.5, lw=2.4, color=COL[nm], mec="white", mew=0.6, label=nm if (i == 0 and p == "s8") else None)
    ax.set_xlabel(lab); ax.set_yticks(range(4)); ax.set_yticklabels([f"{'held' if f == 'held' else 'free'}, k ≤ {k}" for f, k in ROWS]); ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
    if p == "h":
        ax.axvspan(0.55, 0.85, color=GRID, alpha=0.25, lw=0); ax.set_xlim(0.54, 0.86)
axs[1].legend(loc="lower right", fontsize=8.5)
fig.suptitle("HEFT P(k), phases marginalised (dotted: truth; thick: error on the mean; thin: mean posterior sd; h's prior is the whole axis)", x=0.01, ha="left", fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, 0.94)); fig.savefig("/global/u1/c/cjacobus/LocalPM/figures/cosmo3_pk.png", dpi=140, facecolor="white")
