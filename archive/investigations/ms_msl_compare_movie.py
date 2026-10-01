"""Side-by-side movie: HMC with the exact vs the multiscale likelihood (MULTISCALE_RESULTS.md sec 8).

Rows: TARGET (truth initial field, truth dark matter, the truth's NOISELESS galaxies -- the
notebook's GAL_TARGET = "truth" option, so every row compares noiseless model fields; the noisy
data's percentile limits would flatten the chains' panels) and one row per chain,
from the `frames.npz` each `ms_msl_hmc.py` MSL_MOVIE run writes. Columns and styling follow the
house six-panel format (`anneal_six_panel_format.ipynb`: cmocean:balance for the initial field, the
balance-derived black-extended halves for dark matter and galaxies, the same smoothing and asinh
stretches), with every colour limit FIXED from the target so the rows are comparable across frames.
Each chain's galaxy panel shows what its likelihood compares at that iteration (the multiscale
chain's current kernel, sqrt(W_eff), under the k = 0.6 display taper). Below: two convergence traces
with a marker at the current iteration -- the exact-target potential against the truth-start chain's
stationary band, and the highest 8 Mpc/h initial-field peak (`ms_msl_analysis.py peaks`).

usage: python ms_msl_compare_movie.py OUT_NAME Y_TAG MOVIE:TAG:label [MOVIE:TAG:label ...]
       (MOVIE = the MSL_MOVIE name, TAG = the run tag; the first chain's data panel is the target)
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import animation
from scipy.ndimage import gaussian_filter
from cmap import Colormap

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from hyppm.balance_cmaps import balance_blue, balance_red   # noqa: E402

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
OUT = Path(os.environ.get("SIX_OUT_DIR", "/pscratch/sd/c/cjacobus/hyppm_movies"))
OUTJ = HERE.parent / "results"
matplotlib.rcParams["animation.ffmpeg_path"] = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"

# format knobs (the notebook's values)
IC_SMOOTH_MPC, IC_LIM_PCT = 4.0, 99.5
DM_SOFT, DM_LIM_PCT = 1.0, (0.5, 99.9)
GAL_SOFT, GAL_LIM_PCT = 3.0, (0.5, 99.9)
PANEL, DPI, FPS = 2.55, 120, 4
CHAIN_COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]    # validated categorical slots 1-3 (dataviz)


def main():
    out_name, ytag = sys.argv[1], sys.argv[2]
    specs = [a.split(":", 2) for a in sys.argv[3:]]
    runs = []
    for movie, tag, label in specs:
        d = RUNS / f"ms_msl_movie_{movie}"
        z = np.load(d / "frames.npz")
        meta = json.load(open(d / "meta.json"))
        hist = json.load(open(OUTJ / f"msl_hmc_{tag}.json"))["hist"]
        runs.append(dict(z=z, meta=meta["meta"], hist=hist, label=label, tag=tag))
    n = min(len(r["meta"]) for r in runs)
    dx = json.load(open(RUNS / f"ms_msl_movie_{specs[0][0]}" / "meta.json"))["dx"]
    hy = json.load(open(OUTJ / f"msl_hmc_{ytag}.json"))["hist"]
    uy = np.array([h["U_exact"] for h in hy])[20:]
    u0, us = float(uy.mean()), float(uy.std())
    pk = {}
    pj = OUTJ / "msl_peaks_cold.json"
    if pj.exists():
        P = json.load(open(pj))
        for r in runs:
            if r["tag"] in P["chains"]:
                rows = P["chains"][r["tag"]]["rows"]
                pk[r["tag"]] = (np.array([q["rec"] for q in rows]), np.array([q["max_nu"] for q in rows]))
        truth_nu = P["truth"]["max_nu"]
    else:
        truth_nu = None

    sig = IC_SMOOTH_MPC / dx
    z0 = runs[0]["z"]
    t_ic = gaussian_filter(z0["six_truth_ic"], sig, mode="wrap")
    t_dm = np.arcsinh(z0["six_truth_dm"] / DM_SOFT)
    t_gal = np.arcsinh(z0[f"six_tsm{n - 1}"] / GAL_SOFT)       # noiseless truth, the exact kernel
    ic_lim = float(np.percentile(np.abs(t_ic), IC_LIM_PCT))
    dm_lo, dm_hi = np.percentile(t_dm, DM_LIM_PCT)
    g_lo, g_hi = np.percentile(t_gal, GAL_LIM_PCT)
    cm_ic = Colormap("cmocean:balance").to_mpl()
    cm_dm = balance_red().reversed().to_mpl()
    cm_gal = balance_blue().to_mpl()
    box = t_ic.shape[0] * dx

    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"],
                         "mathtext.fontset": "cm", "font.size": 10, "xtick.direction": "in",
                         "ytick.direction": "in", "axes.linewidth": 1.0})
    nrow = 1 + len(runs)
    TR, GAP, TOP, BOT = 2.1, 0.75, 0.8, 0.55     # trace-row height, image-trace gap, margins (in)
    W = 3 * PANEL + 0.3 * PANEL + 1.45
    H = nrow * PANEL + 0.1 * PANEL * (nrow - 1) + TOP + GAP + TR + BOT

    def draw(i):
        fig = plt.figure(figsize=(W, H))
        gi = fig.add_gridspec(nrow, 3, left=1.25 / W, right=1 - 0.2 / W, top=1 - TOP / H,
                              bottom=(BOT + TR + GAP) / H, hspace=0.1, wspace=0.1)
        gt = fig.add_gridspec(1, 2, left=1.25 / W, right=1 - 0.2 / W, top=(BOT + TR) / H,
                              bottom=BOT / H, wspace=0.28)
        it = runs[0]["meta"][i]["it"]
        fig.suptitle("HMC from a cold start (prior draw): exact vs multiscale likelihood"
                     f"    iteration {runs[0]['hist'][min(i, len(runs[0]['hist']) - 1)]['it'] + 1}",
                     y=1 - 0.25 / H, fontsize=12.5)
        rows = [("TARGET", t_ic, t_dm, t_gal, "truth (galaxies noiseless)")]
        for r in runs:
            m = r["meta"][i]
            rows.append((r["label"], gaussian_filter(r["z"][f"six_ic{i}"], sig, mode="wrap"),
                         np.arcsinh(r["z"][f"six_dm{i}"] / DM_SOFT),
                         np.arcsinh(r["z"][f"six_gsm{i}"] / GAL_SOFT),
                         r"$\cos\Delta\phi$ " + " ".join(f"{c:+.2f}" for c in m["cos"][:4])))
        titles = [r"initial field $\delta_{\rm IC}$", r"dark matter $\rho/\bar\rho$",
                  r"galaxies $\delta_g^{\,s}$ (likelihood kernel)"]
        for j, (lab, a, b, c, sub) in enumerate(rows):
            for k, (arr, cm, lo, hi) in enumerate([(a, cm_ic, -ic_lim, ic_lim), (b, cm_dm, dm_lo, dm_hi),
                                                  (c, cm_gal, g_lo, g_hi)]):
                ax = fig.add_subplot(gi[j, k])
                ax.imshow(arr.T, origin="lower", cmap=cm, vmin=lo, vmax=hi,
                          extent=[0, box, 0, box], interpolation="nearest")
                ax.set_xticks([0, 100, 200]); ax.set_yticks([0, 100, 200])
                ax.tick_params(labelsize=8, top=True, right=True)
                if j < nrow - 1:
                    ax.set_xticklabels([])
                else:
                    ax.set_xlabel(r"$x$  [$h^{-1}$Mpc]", fontsize=9)
                if k > 0:
                    ax.set_yticklabels([])
                if j == 0:
                    ax.set_title(titles[k], fontsize=10.5)
                if k == 0:
                    ax.text(-0.42, 0.5, lab, transform=ax.transAxes, rotation=90, ha="center",
                            va="center", fontsize=10.5, fontweight="bold",
                            color="0.1" if j == 0 else CHAIN_COLORS[j - 1])
                    ax.text(-0.28, 0.5, sub, transform=ax.transAxes, rotation=90, ha="center",
                            va="center", fontsize=7.5, color="0.3")
        # convergence traces
        axu = fig.add_subplot(gt[0, 0])
        axp = fig.add_subplot(gt[0, 1])
        for q, r in enumerate(runs):
            h = r["hist"]
            its = np.array([e["it"] + 1 for e in h])
            u = (np.array([e["U_exact"] for e in h]) - u0) / us
            axu.plot(its, u, color=CHAIN_COLORS[q], lw=1.5, label=r["label"])
            cur = min(i, len(h) - 1)
            axu.plot([its[cur]], [u[cur]], "o", color=CHAIN_COLORS[q], ms=6, mec="white", mew=1.2)
            if r["tag"] in pk:
                rr, nu = pk[r["tag"]]
                axp.plot(rr, nu, color=CHAIN_COLORS[q], lw=1.5)
                jj = int(np.searchsorted(rr, cur, side="right") - 1)
                axp.plot([rr[max(jj, 0)]], [nu[max(jj, 0)]], "o", color=CHAIN_COLORS[q], ms=6,
                         mec="white", mew=1.2)
        axu.axhspan(-3, 3, color="0.9", zorder=0)
        axu.set_yscale("symlog", linthresh=3)
        axu.set_xlabel("iteration", fontsize=9)
        axu.set_ylabel(r"$(U-\langle U_{\rm eq}\rangle)/\sigma_U$", fontsize=9)
        axu.set_title("energy vs the stationary truth-start chain (grey band: $\\pm3\\sigma$)", fontsize=8.5)
        axu.tick_params(labelsize=8)
        axu.legend(fontsize=7.5, frameon=False, loc="upper right")
        if truth_nu:
            axp.axhline(truth_nu, color="0.5", lw=0.8, ls=":")
        axp.set_xlabel("iteration", fontsize=9)
        axp.set_ylabel(r"max $\nu_8$", fontsize=9)
        axp.set_title("highest 8 Mpc/h initial-field peak (dotted: truth)", fontsize=8.5)
        axp.tick_params(labelsize=8)
        for a in (axu, axp):
            a.grid(True, color="0.92", lw=0.5)
        return fig

    OUT.mkdir(parents=True, exist_ok=True)
    fig = draw(n - 1)
    fig.savefig(OUT / f"{out_name}_last.png", dpi=150)
    plt.close(fig)
    writer = animation.FFMpegWriter(fps=FPS, bitrate=4000)
    fig = draw(0)
    with writer.saving(fig, str(OUT / f"{out_name}.mp4"), dpi=DPI):
        for i in range(n):
            plt.close(fig)
            fig = draw(i)
            writer.fig = fig
            writer.grab_frame()
    plt.close(fig)
    print(f"  wrote {OUT / out_name}.mp4 ({n} frames) and {out_name}_last.png", flush=True)


if __name__ == "__main__":
    main()
