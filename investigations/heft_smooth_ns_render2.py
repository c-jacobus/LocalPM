"""2x2 renderer for the continuous-N_s MAP runs: density slices on top, Delta T/T and r(k) below.

Style follows `~/KALEIDO/Stat_Plots.ipynb` (serif/Times, `mathtext.fontset="cm"`,
`axes.labelsize=14`, inward ticks on all four sides, `axes.linewidth=1.2`, frameless legends).

LAYOUT is built from explicit inch-based axes rectangles rather than a GridSpec, because the
requirement is that the top and bottom panels' left and right edges be CO-LINEAR. A GridSpec
cannot deliver that for an `aspect="equal"` image: matplotlib shrinks the image axes inside its
cell to make the box square, so the drawn edges no longer line up with the plot axes below. Here
the top row's HEIGHT is set equal to the column WIDTH, so the box is square by construction and
`aspect` never has to resize anything -- the top squares expand to the full column width, which
is also what keeps the image resolution up (825 px across for 128 data pixels at dpi=200, vs
~510 px in the GridSpec version).

BOTTOM LEFT is the transfer-function residual `Delta T/T = sqrt(P_fit/P_true) - 1`, on a linear
axis over a +-50% range. That is the quantity a transfer/calibration argument is actually made
in, and it is the amplitude half of the error budget; `r(k)` beside it is the phase half. The two
together are this project's standard pair, and both are shell-aggregated before ratioing.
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

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/pscratch/sd/c/cjacobus/hyppm_runs/smooth_ns_movie_tslavedfull")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
C_LATE, C_INI, INK2 = "#1b529a", "#eb6834", "#52514e"
S_ASINH = 1.0
K_CEIL = 0.456                      # F(k)=1 information ceiling at DESI-LRG density
TAPER_W = 6.0
DPI = 200

# --- inch geometry; the top row's height IS the column width, so the squares fill the column ---
W = 10.0
M_L, M_R, GAP_X = 0.95, 0.18, 0.62
COL_W = (W - M_L - M_R - GAP_X) / 2.0
M_T, GAP_Y, ROW2_H, M_B = 0.95, 0.92, 2.85, 1.35
H = M_T + COL_W + GAP_Y + ROW2_H + M_B

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14, "axes.titlesize": 13.5, "legend.fontsize": 10.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def arr(M, key):
    return onp.asarray([[onp.nan if v is None else v for v in m[key]] for m in M])


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    M = meta["meta"]
    z = onp.load(SRC / "frames.npz")
    frames = [z[f"f{i}"] for i in range(len(M))]
    truth = z["truth"]
    box, n = meta["boxsize"], len(M)
    kb = onp.asarray(meta["kb_cen"])
    # Delta T/T = sqrt(P_fit/P_true) - 1
    dT_l = onp.sqrt(arr(M, "pk_late")) - 1.0
    dT_i = onp.sqrt(arr(M, "pk_ini")) - 1.0
    r_l, r_i = arr(M, "r_late"), arr(M, "r_ini")
    kms = onp.asarray([m["k_max"] for m in M])
    svals = onp.asarray([m["s"] for m in M])
    lo, hi = stretch(truth).min(), stretch(truth).max()

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    x1, x2 = M_L / W, (M_L + COL_W + GAP_X) / W
    cw = COL_W / W
    y_top = (M_B + ROW2_H + GAP_Y) / H
    h_top = COL_W / H
    y_bot, h_bot = M_B / H, ROW2_H / H
    ax_t = fig.add_axes([x1, y_top, cw, h_top])
    ax_f = fig.add_axes([x2, y_top, cw, h_top])
    ax_p = fig.add_axes([x1, y_bot, cw, h_bot])
    ax_r = fig.add_axes([x2, y_bot, cw, h_bot])

    ext = [0, box, 0, box]
    ax_t.imshow(stretch(truth).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo, vmax=hi,
                interpolation="nearest", aspect="auto")
    im = ax_f.imshow(stretch(frames[0]).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo,
                     vmax=hi, interpolation="nearest", aspect="auto")
    ax_t.set_title(r"truth  $\delta_g^{\,s}(z=0)$")
    for ax in (ax_t, ax_f):
        ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.minorticks_off()
    ax_t.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
    ax_f.tick_params(labelleft=False)

    for ax in (ax_p, ax_r):
        ax.set_xscale("log")
        ax.set_xlim(kb[0], kb[-1])
        ax.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_locator(LogLocator(subs="all", numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax_p.set_ylim(-0.5, 0.5)
    ax_p.set_ylabel(r"$\Delta T / T$")
    ax_p.axhline(0.0, color="k", linestyle="-", alpha=0.3, linewidth=0.8)
    for lv in (-0.1, 0.1):
        ax_p.axhline(lv, color="k", linestyle=":", alpha=0.25, linewidth=0.8)
    ax_r.set_ylim(-0.12, 1.05)
    ax_r.set_ylabel(r"$r(k)$")
    ax_r.axhline(1.0, color="k", linestyle="-", alpha=0.3, linewidth=0.8)
    ax_r.axhline(0.5, color="k", linestyle="--", alpha=0.25, linewidth=0.8)

    lines = {}
    for ax, key in ((ax_p, "p"), (ax_r, "r")):
        lines[key + "_late"] = ax.plot([], [], color=C_LATE, lw=2.0, ls="-")[0]
        lines[key + "_ini"] = ax.plot([], [], color=C_INI, lw=1.6, ls="--")[0]
        lines[key + "_kmax"] = ax.axvline(kms[0], color="k", lw=1.3, ls="-", alpha=0.8)
        lines[key + "_tap"] = ax.axvline(kms[0] * onp.sqrt(TAPER_W), color=INK2, lw=1.0,
                                         ls=":", alpha=0.75)
        ax.axvline(K_CEIL, color="#1baf7a", lw=1.2, ls="-.", alpha=0.55)

    ax_r.legend(handles=[
        Line2D([0], [0], color=C_LATE, lw=2.0, label=r"$\delta_g^{\,s}(z=0)$"),
        Line2D([0], [0], color=C_INI, lw=1.6, ls="--", label=r"$\delta_L$ (initial)"),
        Line2D([0], [0], color="k", lw=1.3, label=r"$k_{\rm max}$"),
        Line2D([0], [0], color=INK2, lw=1.0, ls=":", label="taper edge"),
        Line2D([0], [0], color="#1baf7a", lw=1.2, ls="-.", alpha=0.6,
               label=r"$F(k)\!=\!1$ ceiling"),
    ], frameon=False, loc="lower left", ncol=1, handlelength=1.9, labelspacing=0.26,
        borderaxespad=0.6)

    sup = fig.suptitle("", fontsize=14.5, y=1.0 - 0.34 / H)
    cap = (f"$L$={box:.0f} $h^{{-1}}$Mpc, RES={meta['res']}, $z=0$.  $s$: "
           f"1$\\to${meta['n_s_final']} with $k_{{\\rm max}}$ slaved to $s$, then the band "
           f"opened to the axis Nyquist at fixed $s$.\n"
           f"$R_L$={meta['R_L']:.2f} $h^{{-1}}$Mpc invariant;  $n_q$={meta['n_q']};  rms noise = "
           f"{onp.sqrt(meta['noise_frac']):.1f}$\\times$ rms signal.  Slices: native "
           f"{meta['res']}$^2$ px, shared asinh scale, no smoothing.")
    fig.text(0.5, 0.17 / H, cap, ha="center", color="0.25", fontsize=9.8, linespacing=1.7)

    def update(i):
        im.set_data(stretch(frames[i]).T)
        lines["p_late"].set_data(kb, dT_l[i])
        lines["p_ini"].set_data(kb, dT_i[i])
        lines["r_late"].set_data(kb, r_l[i])
        lines["r_ini"].set_data(kb, r_i[i])
        for key in ("p", "r"):
            lines[key + "_kmax"].set_xdata([kms[i], kms[i]])
            lines[key + "_tap"].set_xdata([kms[i] * onp.sqrt(TAPER_W)] * 2)
        ax_f.set_title(f"MAP fit — $s$={svals[i]:.2f},  "
                       f"$k_{{\\rm max}}$={kms[i]:.3f},  iter {max(M[i]['it'], 0)}")
        sup.set_text(f"Continuous-$N_s$ MAP, late-time redshift space"
                     f"      $-\\ln P$ = {M[i]['nlp']:.4e}")
        return [im, *lines.values()]

    out = OUTDIR / f"heft_smooth_ns_2x2_res{meta['res']}_L{box:.0f}_z0{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=12, dpi=DPI)
    print(f"saved {out}  ({n} frames, {int(W*DPI)}x{int(H*DPI)} px)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=DPI)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
