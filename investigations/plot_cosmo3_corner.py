"""SAMPLING_RESULTS 9.47: corner plot of (omega_m, ln 10^10 A_s, h) from HEFT P(k), phases marginalised: held-out Abacus boxes vs self-mocks.
    python plot_cosmo3_corner.py  ->  figures/cosmo3_pk_corner_{free,held}_k{0.3,0.2}.png
Thin contours and lines: each box's posterior (68%). Filled: the boxes' posteriors pooled (a mixture showing where they sit, 68 / 95%: NOT a combined constraint)."""
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

D = "/pscratch/sd/c/cjacobus/hyppm_runs/cosmo3_pk_sat"; FIG = "/global/u1/c/cjacobus/LocalPM/figures"
TE = ["3001", "3003", "3005", "3009", "3012", "3013", "3014"]; MK = [f"m{k}" for k in range(8)]
LO = np.array([0.15, np.log(0.68), 0.55]); HI = np.array([0.50, np.log(0.95), 0.85]); E = np.load(f"{D}/emu.npz"); DEG = int(E["deg"]); bA = E["bA"]
INK, MUTED, GRID = "#1f1f1e", "#6b6a65", "#e4e3de"; COL = {"Abacus": "#2a78d6", "self-mocks": "#eb6834"}
NAMES = [r"$\omega_m$", r"$\ln(10^{10}A_s)$", r"$h$"]; TR = [0.14303, 2.9843, 0.6736]; RG = [(0.09, 0.24), (2.2, 3.9), (0.55, 0.85)]


def lnA_of(phi):
    z = 2 * (phi - LO) / (HI - LO) - 1; t = [np.ones(len(z))]
    for a in range(DEG + 1):
        for b in range(DEG + 1 - a):
            for c in range(DEG + 1 - a - b):
                if a + b + c > 0:
                    t.append(z[:, 0] ** a * z[:, 1] ** b * z[:, 2] ** c)
    return np.stack(t, -1) @ bA


def samples(tgt, fr, kc):
    A = np.load(f"{D}/chains_{tgt}_{fr}_k{kc}.npy"); n = A.shape[1]; p = A[:, n // 3:].reshape(-1, A.shape[-1])[:, :3]
    return np.stack([p[:, 0] * p[:, 2] ** 2, lnA_of(p), p[:, 2]], -1)


def levels(H, fr_):
    v = np.sort(H.ravel())[::-1]; c = np.cumsum(v) / v.sum()
    return [v[np.searchsorted(c, f)] for f in fr_]


def hist2(x, y, rx, ry, nb=60, sm=1.6):
    H, xe, ye = np.histogram2d(x, y, bins=nb, range=[rx, ry]); H = gaussian_filter(H, sm)
    return H, 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])



def main():
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False, "text.color": INK})
    for fr, kc in (("free", "0.3"), ("free", "0.2"), ("held", "0.2")):
        S = {"Abacus": [samples(b, fr, kc) for b in TE], "self-mocks": [samples(b, fr, kc) for b in MK]}
        fig, axs = plt.subplots(3, 3, figsize=(8.2, 8.2))
        for i in range(3):
            for j in range(3):
                ax = axs[i, j]
                if j > i:
                    ax.axis("off"); continue
                for nm, L in S.items():
                    pool = np.concatenate(L)
                    if i == j:
                        xs = np.linspace(*RG[i], 200)
                        for s in L:
                            h_, e_ = np.histogram(s[:, i], bins=50, range=RG[i], density=True); ax.plot(0.5 * (e_[1:] + e_[:-1]), gaussian_filter(h_, 1.5), color=COL[nm], lw=0.6, alpha=0.5)
                        h_, e_ = np.histogram(pool[:, i], bins=50, range=RG[i], density=True); ax.plot(0.5 * (e_[1:] + e_[:-1]), gaussian_filter(h_, 1.5), color=COL[nm], lw=2)
                    else:
                        H, xc, yc = hist2(pool[:, j], pool[:, i], RG[j], RG[i]); lv = levels(H, (0.68, 0.95))
                        ax.contourf(xc, yc, H.T, levels=[lv[1], lv[0], H.max() * 1.01], colors=[COL[nm], COL[nm]], alpha=0.16)
                        ax.contour(xc, yc, H.T, levels=[lv[1], lv[0]], colors=COL[nm], linewidths=[0.9, 1.5])
                        for s in L:
                            H1, xc, yc = hist2(s[:, j], s[:, i], RG[j], RG[i], nb=45, sm=1.8)
                            ax.contour(xc, yc, H1.T, levels=[levels(H1, (0.68,))[0]], colors=COL[nm], linewidths=0.5, alpha=0.5)
                ax.axvline(TR[j], color=INK, lw=0.9, ls=":")
                if i != j:
                    ax.axhline(TR[i], color=INK, lw=0.9, ls=":"); ax.plot(TR[j], TR[i], "+", color=INK, ms=7, mew=1.2); ax.set_ylim(*RG[i])
                else:
                    ax.set_yticks([])
                ax.set_xlim(*RG[j]); ax.grid(color=GRID, lw=0.4); ax.set_axisbelow(True)
                if i == 2:
                    ax.set_xlabel(NAMES[j], fontsize=11)
                else:
                    ax.set_xticklabels([])
                if j == 0 and i > 0:
                    ax.set_ylabel(NAMES[i], fontsize=11)
                elif j != i:
                    ax.set_yticklabels([])
        h = [plt.Line2D([], [], color=COL["Abacus"], lw=2, label="Abacus: 7 held-out boxes"), plt.Line2D([], [], color=COL["self-mocks"], lw=2, label="self-mocks: 8"),
             plt.Line2D([], [], color=MUTED, lw=2, label="thick: boxes pooled, 68 / 95% (a mixture)"), plt.Line2D([], [], color=MUTED, lw=0.6, label="thin: each box, 68%"), plt.Line2D([], [], color=INK, lw=0.9, ls=":", label="truth")]
        axs[0, 2].legend(handles=h, loc="upper right", fontsize=9)
        lab = "coefficients free (physical prior)" if fr == "free" else "coefficients held"
        fig.suptitle(f"HEFT P(k), phases marginalised, {lab}, k ≤ {kc}", x=0.02, ha="left", fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.97)); fig.savefig(f"{FIG}/cosmo3_pk_corner_{fr}_k{kc}.png", dpi=140, facecolor="white"); plt.close(fig)
    print("written")


if __name__ == "__main__":
    main()
