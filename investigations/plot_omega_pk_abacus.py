"""SAMPLING_RESULTS 9.43: Omega_m per held-out Abacus box from the S3 P(k) likelihood, absolute field, coefficients held vs free (physical prior).
    python plot_omega_pk_abacus.py  ->  figures/omega_pk_abacus_s3.png
Reads results/omega_pksbib_s3_abacus{,bgs}_r256_b500_m<box>_phys{,_k0.3}.json (omega_pk_sbi_bias.py infer)."""
import json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RES = "/global/u1/c/cjacobus/LocalPM/results"; FIG = "/global/u1/c/cjacobus/LocalPM/figures"
BOXES = ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]; TRUTH = 0.31522
COL = dict(held="#2a78d6", free="#eb6834")          # the validated palette order
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK})
load = lambda t, b, s: json.load(open(f"{RES}/omega_pksbib_s3_{t}_r256_b500_m{b}_phys{s}.json"))
fig, axs = plt.subplots(2, 2, figsize=(10, 7.6), sharex=True, sharey=True)
for i, (t, hod) in enumerate((("abacus", "sat HOD (f_sat 0.28)"), ("abacusbgs", "bgs HOD (f_sat 0.07)"))):
    for j, (s, kl) in enumerate((("", "k <= 0.4"), ("_k0.3", "k <= 0.3"))):
        ax = axs[i, j]; R = [load(t, b, s) for b in BOXES]
        ax.axvline(TRUTH, color=INK, lw=1, ls=":")
        for off, key in ((0.17, "held"), (-0.17, "free")):
            m = np.array([r[key]["mean"] for r in R]); e = np.array([r[key]["sd"] for r in R]); y = np.arange(len(BOXES))[::-1] + 2 + off
            ax.errorbar(m, y, xerr=e, fmt="o", ms=4.5, lw=1.4, color=COL[key], mec="white", mew=0.6, label=f"coefficients {key}")
            ax.errorbar(m.mean(), 1 + off, xerr=m.std(ddof=1) / np.sqrt(len(m)), fmt="D", ms=6, lw=2, color=COL[key], mec="white", mew=0.6)
            if not s:
                M = [load(t, f"m{k}", "") for k in range(8)]; mm = np.array([r[key]["mean"] for r in M])
                ax.errorbar(mm.mean(), 0 + off, xerr=mm.std(ddof=1) / np.sqrt(len(mm)), fmt="s", ms=5.5, lw=2, color=COL[key], mec="white", mew=0.6)
        ax.axhline(1.55, color=GRID, lw=0.8); ax.set_title(f"{hod}, {kl}")
        ax.set_yticks(list(range(0, len(BOXES) + 2))); ax.set_yticklabels(["self-mocks (8), mean", "Abacus boxes, mean"] + [f"ph{b}" for b in BOXES[::-1]])
        ax.grid(axis="x", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(length=0)
for ax in axs[1]:
    ax.set_xlabel(r"$\Omega_m$ (dotted: truth 0.3152)")
axs[0, 1].legend(loc="lower right", fontsize=8.5)
fig.suptitle("S3 P(k) on held-out AbacusSummit boxes (500 Mpc/h, z = 0.2): box posterior mean +- sd; means +- error on the mean", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{FIG}/omega_pk_abacus_s3.png", dpi=140, facecolor="white")
