"""Exploration movie for `heft_hmc_phases.py`: the chain's current state and its running
posterior mean, at native resolution, with the spectral diagnostics under them.

    row 0   delta_L  (initial phases)     truth | current state | running posterior mean
    row 1   delta_g^s (redshift space)    truth | current state | running posterior mean
    row 2   Delta T/T = sqrt(P/P_true) - 1 ;  r(k) ;  -ln P trace with accept marks

Every field panel is the native `RES^2` pixel slice with `interpolation="nearest"` (no
smoothing), the house colour conventions (`heft_smooth_ns_render2.py`: asinh stretch on the
`SEQ` map for the galaxy field, scale set by the truth and shared along the row; a symmetric
diverging map for `delta_L`, scale from the truth's own rms). Style follows the house
renderers (inch-based axes so the panel edges are co-linear, serif/cm fonts).

Usage: python3 heft_hmc_render.py <run_dir> [tag]     ->  results/heft_hmc_explore_res<RES>_L<BOX><tag>.mp4
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
_FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if Path(_FFMPEG).exists():
    matplotlib.rcParams["animation.ffmpeg_path"] = _FFMPEG
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/c/cjacobus/hyppm_runs/hmc_phases_res128")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
C_LATE, C_INI, C_MEAN_L, C_MEAN_I, INK2 = "#1b529a", "#eb6834", "#7fb3e6", "#f4a97f", "#52514e"
S_ASINH = 1.0
DPI = 170
FPS = 12

W = 11.0
M_L, M_R, GAP_X = 0.95, 0.18, 0.30
COL_W = (W - M_L - M_R - 2 * GAP_X) / 3.0
M_T, GAP_Y, ROW3_H, M_B = 0.80, 0.30, 2.45, 1.15
H = M_T + 2 * COL_W + GAP_Y + 0.55 + ROW3_H + M_B

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 13, "axes.titlesize": 12.5, "legend.fontsize": 9.5,
    "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.1,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def arr(M, key):
    return onp.asarray([[onp.nan if v is None else v for v in m[key]] if key in m else
                        [onp.nan] * len(M[-1]["pk_late"]) for m in M])


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    M = meta["meta"]
    z = onp.load(SRC / "frames.npz")
    n = len(M)
    box, res = meta["boxsize"], meta["res"]
    kb = onp.asarray(meta["kb_cen"])
    tr_i, tr_l = z["truth_ini"], z["truth"]
    ic = [z[f"ic{i}"] for i in range(n)]
    fl = [z[f"f{i}"] for i in range(n)]
    icm = [z[f"icm{i}"] for i in range(n)]
    ml = [z[f"m{i}"] for i in range(n)]
    dT_l, dT_i = onp.sqrt(arr(M, "pk_late")) - 1, onp.sqrt(arr(M, "pk_ini")) - 1
    r_l, r_i = arr(M, "r_late"), arr(M, "r_ini")
    dTm_l, dTm_i = onp.sqrt(arr(M, "pk_late_mean")) - 1, onp.sqrt(arr(M, "pk_ini_mean")) - 1
    rm_l, rm_i = arr(M, "r_late_mean"), arr(M, "r_ini_mean")
    nlp = onp.asarray([m["nlp"] for m in M])
    acc = onp.asarray([m["accept"] for m in M])
    phase = [m["phase"] for m in M]
    n_smp = onp.asarray([m["n_sample"] for m in M])
    eps = onp.asarray([m["eps"] for m in M])
    n_warm = int(onp.sum([p == "warm" for p in phase]))

    ext = [0, box, 0, box]
    v_i = 2.5 * float(onp.std(tr_i))
    lo_l, hi_l = float(stretch(tr_l).min()), float(stretch(tr_l).max())

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    xs = [(M_L + c * (COL_W + GAP_X)) / W for c in range(3)]
    cw, ch = COL_W / W, COL_W / H
    y0 = (M_B + ROW3_H + 0.55 + GAP_Y + COL_W) / H       # row 0 (top)
    y1 = (M_B + ROW3_H + 0.55 + GAP_Y) / H               # row 1
    y2, h2 = M_B / H, ROW3_H / H
    ims = []
    titles0 = ["truth", "current state", "posterior mean"]
    for c, a in enumerate([tr_i, ic[0], icm[0]]):
        ax = fig.add_axes([xs[c], y0, cw, ch])
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap="RdBu_r", vmin=-v_i, vmax=v_i,
                       interpolation="nearest", aspect="auto")
        ax.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False,
                       labelleft=(c == 0))
        ax.minorticks_off()
        ax.set_title(titles0[c] + r"   $\delta_L$")
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        ims.append(im)
    for c, a in enumerate([tr_l, fl[0], ml[0]]):
        ax = fig.add_axes([xs[c], y1, cw, ch])
        im = ax.imshow(stretch(a).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo_l, vmax=hi_l,
                       interpolation="nearest", aspect="auto")
        ax.tick_params(which="both", direction="in", top=True, right=True, labelleft=(c == 0))
        ax.minorticks_off()
        ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax.text(0.035, 0.962, r"$\delta_g^{\,s}$", transform=ax.transAxes, ha="left", va="top",
                fontsize=13)
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        ims.append(im)

    G3 = 0.78                                   # wider gaps: the bottom row carries y-labels
    pw3 = (W - M_L - M_R - 2 * G3) / 3.0
    x3 = [(M_L + c * (pw3 + G3)) / W for c in range(3)]
    ax_p = fig.add_axes([x3[0], y2, pw3 / W, h2])
    ax_r = fig.add_axes([x3[1], y2, pw3 / W, h2])
    ax_t = fig.add_axes([x3[2], y2, pw3 / W, h2])
    for ax in (ax_p, ax_r):
        ax.set_xscale("log"); ax.set_xlim(kb[0], kb[-1])
        ax.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_locator(LogLocator(subs="all", numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax_p.set_ylim(-1.0, 0.5); ax_p.set_ylabel(r"$\Delta T/T$")
    ax_p.axhline(0, color="k", alpha=0.3, lw=0.8)
    ax_r.set_ylim(-0.12, 1.05); ax_r.set_ylabel(r"$r(k)$")
    ax_r.axhline(1, color="k", alpha=0.3, lw=0.8); ax_r.axhline(0.5, color="k", ls="--", alpha=0.25, lw=0.8)
    L = {}
    for ax, key in ((ax_p, "p"), (ax_r, "r")):
        L[key + "_ml"] = ax.plot([], [], color=C_MEAN_L, lw=3.2, ls="-", alpha=0.9)[0]
        L[key + "_mi"] = ax.plot([], [], color=C_MEAN_I, lw=2.6, ls="--", alpha=0.9)[0]
        L[key + "_l"] = ax.plot([], [], color=C_LATE, lw=1.6, ls="-")[0]
        L[key + "_i"] = ax.plot([], [], color=C_INI, lw=1.3, ls="--")[0]
    ax_r.legend(handles=[
        Line2D([0], [0], color=C_LATE, lw=1.6, label=r"state $\delta_g^{\,s}$"),
        Line2D([0], [0], color=C_INI, lw=1.3, ls="--", label=r"state $\delta_L$"),
        Line2D([0], [0], color=C_MEAN_L, lw=3.2, label=r"mean $\delta_g^{\,s}$"),
        Line2D([0], [0], color=C_MEAN_I, lw=2.6, ls="--", label=r"mean $\delta_L$"),
    ], frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.25, borderaxespad=0.5)
    its = onp.arange(n)
    ax_t.plot(its, nlp, color=INK2, lw=1.0)
    ax_t.scatter(its[acc == 1], nlp[acc == 1], s=6, color=C_LATE, zorder=3)
    ax_t.scatter(its[acc == 0], nlp[acc == 0], s=6, color="#c0392b", marker="x", zorder=3)
    if n_warm > 0:
        ax_t.axvspan(-0.5, n_warm - 0.5, color="0.9", zorder=0)
    ax_t.set_xlim(-0.5, n - 0.5)
    ax_t.set_xlabel("iteration"); ax_t.set_ylabel(r"$-\ln P$")
    ax_t.tick_params(which="both", direction="in", top=True, right=True)
    cur = ax_t.axvline(0, color="k", lw=1.2)
    ax_t.text(0.97, 0.04, "warm-up shaded; blue = accept, red x = reject", transform=ax_t.transAxes,
              ha="right", va="bottom", fontsize=8.5, color="0.3")
    sup = fig.suptitle("", fontsize=11.5, y=1.0 - 0.30 / H)
    cap = (f"$L$={box:.0f} $h^{{-1}}$Mpc, RES={res}, $z=0$, HEFT RSD galaxies, $n_s$={meta['n_s_final']}.  "
           f"HMC in whitened real-space coordinates, Fisher-diagonal mass matrix at the MAP,\n"
           f"$L_{{\\rm leap}}\\sim${meta['hmc']['n_leap']}, "
           f"$\\epsilon$ dual-averaged over {meta['hmc']['n_warm']} warm-up iterations, then frozen.  "
           f"Native {res}$^2$ px slices, no smoothing; asinh stretch on $\\delta_g^{{\\,s}}$ from the truth,\n"
           f"$\\pm 2.5\\,\\sigma$ linear on $\\delta_L$.  Only $\\delta_g^{{\\,s}}$ enters the likelihood.")
    fig.text(0.5, 0.14 / H, cap, ha="center", color="0.25", fontsize=8.4, linespacing=1.55)

    def update(i):
        ims[1].set_data(ic[i].T); ims[2].set_data(icm[i].T)
        ims[4].set_data(stretch(fl[i]).T); ims[5].set_data(stretch(ml[i]).T)
        L["p_l"].set_data(kb, dT_l[i]); L["p_i"].set_data(kb, dT_i[i])
        L["r_l"].set_data(kb, r_l[i]); L["r_i"].set_data(kb, r_i[i])
        L["p_ml"].set_data(kb, dTm_l[i]); L["p_mi"].set_data(kb, dTm_i[i])
        L["r_ml"].set_data(kb, rm_l[i]); L["r_mi"].set_data(kb, rm_i[i])
        cur.set_xdata([i, i])
        ph = "warm-up" if phase[i] == "warm" else "sampling"
        sup.set_text(f"HMC over the initial phases — it {M[i]['it']} ({ph}),  "
                     f"$\\epsilon$={eps[i]:.3f},  {'accepted' if acc[i] else 'rejected'},  "
                     f"mean over {n_smp[i]} samples,   $-\\ln P$ = {nlp[i]:.4e}")
        return [*ims, *L.values(), cur]

    out = OUTDIR / f"heft_hmc_explore_res{res}_L{box:.0f}{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=FPS, dpi=DPI)
    print(f"saved {out}  ({n} frames, {int(W*DPI)}x{int(H*DPI)} px)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=DPI)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
