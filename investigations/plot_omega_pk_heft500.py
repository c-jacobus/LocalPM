"""SAMPLING_RESULTS 9.32: chains and full posteriors of the phase-marginalised P(k) inference, HEFT, 500 Mpc/h (256^3), physical coefficient prior, c_1 = 1 held.
    python plot_omega_pk_heft500.py  ->  figures/omega_pk_heft500_{chains,posteriors,corner_m<k>}.png
Reads $PSCRATCH/hyppm_runs/omega_pksbib_heft_r256_b500/infer_chains_m<k>_phys.npz (omega_pk_sbi_bias.py infer)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = "/pscratch/sd/c/cjacobus/hyppm_runs/omega_pksbib_heft_r256_b500"
FIG = "/global/u1/c/cjacobus/LocalPM/figures"
MOCKS = range(5)
COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]         # the four chains (starts 0.22, 0.30, 0.41, 0.55): validated palette order
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"
NAMES = [r"$\Omega_m$", r"$c_\delta$", r"$c_{\delta^2}$", r"$c_{s^2}$", r"$c_{\nabla^2}$"]
STARTS = (0.22, 0.30, 0.41, 0.55)
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.titlecolor": INK, "axes.titlelocation": "left",
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "legend.frameon": False, "text.color": INK})
Z = {k: np.load(f"{D}/infer_chains_m{k}_phys.npz") for k in MOCKS}


def truth_of(z):
    return np.r_[float(z["om_true"]), z["c_true"][z["free"]]]


def kde(x, xg):
    bw = 1.06 * x.std() * len(x) ** -0.2
    x = x[:: max(1, len(x) // 4000)]
    p = np.exp(-0.5 * ((xg[:, None] - x[None]) / bw) ** 2).sum(1)
    return p / np.trapezoid(p, xg)


# ---- chains: parameters x mocks
fig, axs = plt.subplots(5, 5, figsize=(14.5, 9.2), sharex=True, sharey="row")
for j, k in enumerate(MOCKS):
    z = Z[k]; ch = z["chains"]; nb = int(z["nburn"]); tr = truth_of(z); th = max(1, ch.shape[1] // 1500)
    for i in range(5):
        ax = axs[i, j]
        for c in range(ch.shape[0]):
            ax.plot(np.arange(ch.shape[1])[::th], ch[c, ::th, i], color=COL[c], lw=0.5, alpha=0.9, label=f"start {STARTS[c]}")
        ax.axhline(tr[i], color=INK, lw=1, ls=":"); ax.axvline(nb, color=MUTED, lw=0.8, ls="--")
        if j == 0:
            ax.set_ylabel(NAMES[i], fontsize=11)
        if i == 0:
            ax.set_title(f"mock {k}")
        if i == 4:
            ax.set_xlabel("Metropolis step")
axs[0, 4].legend(loc="upper right", fontsize=7.5, ncol=2, columnspacing=0.8)
fig.suptitle("HEFT, 500 Mpc/h, phase-marginalised P(k), physical prior: chains (dotted: truth; dashed: end of burn-in)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{FIG}/omega_pk_heft500_chains.png", dpi=140, facecolor="white"); plt.close(fig)

# ---- marginal posteriors: parameters x mocks
fig, axs = plt.subplots(5, 5, figsize=(14.5, 9.2), sharex="row")
rng = [(0.27, 0.37), (-0.1, 1.6), (0.0, 0.7), (-0.5, 0.15), (-3.8, -0.2)]
for j, k in enumerate(MOCKS):
    z = Z[k]; ch = z["chains"]; nb = int(z["nburn"]); tr = truth_of(z); post = ch[:, nb:]
    for i in range(5):
        ax = axs[i, j]; xg = np.linspace(*rng[i], 400); x = post[:, :, i].ravel()
        ax.fill_between(xg, kde(x, xg), color=COL[0], alpha=0.18, lw=0); ax.plot(xg, kde(x, xg), color=COL[0], lw=1.8, label="marginalised")
        if i == 0:
            ax.plot(z["held_om"], z["held_p"], color=COL[1], lw=1.6, label="coefficients held")
        else:
            mu, sd = z["mu"][i - 1], z["sd"][i - 1]
            ax.plot(xg, np.exp(-0.5 * ((xg - mu) / sd) ** 2) / (sd * np.sqrt(2 * np.pi)), color=COL[1], lw=1.4, ls="--", label="prior")
        ax.axvline(tr[i], color=INK, lw=1, ls=":")
        ax.set_xlim(*rng[i]); ax.set_yticks([]); ax.grid(axis="y", visible=False)
        ax.set_title((f"mock {k}: " if i == 0 else "") + f"{x.mean():.3f} $\\pm$ {x.std():.3f}", fontsize=9)
        if j == 0:
            ax.set_ylabel(NAMES[i], fontsize=11)
    axs[0, j].set_xlabel(NAMES[0])
axs[0, 4].legend(loc="upper right", fontsize=7.5); axs[1, 4].legend(loc="upper right", fontsize=7.5)
fig.suptitle("HEFT, 500 Mpc/h, phase-marginalised P(k), physical prior: marginal posteriors (dotted: truth)", x=0.01, ha="left", fontsize=11)
fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{FIG}/omega_pk_heft500_posteriors.png", dpi=140, facecolor="white"); plt.close(fig)

# ---- corner, per mock
for k in MOCKS:
    z = Z[k]; post = z["chains"][:, int(z["nburn"]):].reshape(-1, 5); tr = truth_of(z)
    fig, axs = plt.subplots(5, 5, figsize=(9.2, 9.2))
    for i in range(5):
        for j in range(5):
            ax = axs[i, j]
            if j > i:
                ax.axis("off"); continue
            ax.grid(False)
            if i == j:
                ax.hist(post[:, i], bins=50, range=rng[i], density=True, histtype="stepfilled", color=COL[0], alpha=0.35, ec=COL[0]); ax.axvline(tr[i], color=INK, lw=1, ls=":"); ax.set_yticks([]); ax.set_xlim(*rng[i])
                ax.set_title(f"{post[:, i].mean():.3f} $\\pm$ {post[:, i].std():.3f}", fontsize=8.5)
            else:
                H, xe, ye = np.histogram2d(post[:, j], post[:, i], bins=40, range=[rng[j], rng[i]])
                ax.imshow(H.T, origin="lower", extent=[*rng[j], *rng[i]], aspect="auto", cmap="Blues")
                ax.axvline(tr[j], color=INK, lw=0.8, ls=":"); ax.axhline(tr[i], color=INK, lw=0.8, ls=":")
                r_ = np.corrcoef(post[:, j], post[:, i])[0, 1]
                ax.text(0.04, 0.95, f"r = {r_:+.2f}", transform=ax.transAxes, fontsize=7.5, va="top")
            if i == 4:
                ax.set_xlabel(NAMES[j], fontsize=10)
            else:
                ax.set_xticklabels([])
            if j == 0 and i > 0:
                ax.set_ylabel(NAMES[i], fontsize=10)
            elif j != i:
                ax.set_yticklabels([])
    fig.suptitle(f"HEFT, 500 Mpc/h, P(k) with the phases marginalised, physical prior: mock {k}", x=0.01, ha="left", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{FIG}/omega_pk_heft500_corner_m{k}.png", dpi=130, facecolor="white"); plt.close(fig)
print("figures written")
for k in MOCKS:
    z = Z[k]; ch = z["chains"]; nb = int(z["nburn"]); m = ch[:, nb:, 0].mean(1); post = ch[:, nb:]
    print(f"mock {k}: Om {post[:, :, 0].mean():.4f} +- {post[:, :, 0].std():.4f}; chain means {np.round(m, 4)}; c {np.round(post[:, :, 1:].mean((0, 1)), 3)} +- {np.round(post[:, :, 1:].std((0, 1)), 3)}")
