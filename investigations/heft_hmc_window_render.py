"""Exploration movie for `heft_hmc_phases.py` runs WITH a survey window (`HH_WIN=1`): the chain's
current state, its running posterior mean and running posterior std, at native resolution, with
the profile diagnostics along the window axis under them.

    row 0   delta_L    truth | current state | running posterior mean | running posterior std
    row 1   delta_g^s  truth | current state | running posterior mean | the observed data (footprint)
    row 2   r(x): per-slab correlation of the state / mean with the truth (native, smoothed)
            A(x): per-slab rms of the state / mean over the truth's; running std / prior std
            r(k) over the whole box (state, mean; initial and late)
            -ln P trace with accept marks

Every field panel is the native `RES^2` pixel slice with `interpolation="nearest"` (no
smoothing); colour conventions as `heft_hmc_render.py` (the house renderers). The window edge
(`x = x_edge`, and the periodic one at `x = 0 = L`) is drawn on every field panel; the unobserved
region of the data panel is greyed.

Usage: python3 heft_hmc_window_render.py <run_dir> [tag]
       -> results/heft_hmc_window_explore_res<RES>_L<BOX><tag>.mp4  (+ `_final.png`)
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

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/c/cjacobus/hyppm_runs/hmc_phases_win128")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
C_LATE, C_INI, C_MEAN_L, C_MEAN_I, INK2 = "#1b529a", "#eb6834", "#7fb3e6", "#f4a97f", "#52514e"
C_STD = "#1baf7a"
EDGE_C = "#111111"
S_ASINH = 1.0
DPI = 170
FPS = 12

W = 14.0
M_L, M_R, GAP_X = 0.95, 0.80, 0.30
COL_W = (W - M_L - M_R - 3 * GAP_X) / 4.0
M_T, GAP_Y, ROW3_H, M_B = 0.80, 0.30, 2.45, 1.58
H = M_T + 2 * COL_W + GAP_Y + 0.55 + ROW3_H + M_B

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 12.5, "axes.titlesize": 12, "legend.fontsize": 9,
    "xtick.labelsize": 10, "ytick.labelsize": 10,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.1,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def arr(M, key, n_default):
    return onp.asarray([[onp.nan if v is None else v for v in m[key]] if key in m else
                        [onp.nan] * n_default for m in M])


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    M = meta["meta"]
    z = onp.load(SRC / "frames.npz")
    n = len(M)
    box, res = meta["boxsize"], meta["res"]
    win = meta["window"]
    x_edge = win["x_edge"]
    dx = box / res
    kb = onp.asarray(meta["kb_cen"])
    tr_i, tr_l = z["truth_ini"], z["truth"]
    d_obs = z["data_obs"]
    w2d = z["window"]
    ic = [z[f"ic{i}"] for i in range(n)]
    fl = [z[f"f{i}"] for i in range(n)]
    icm = [z[f"icm{i}"] for i in range(n)]
    ml = [z[f"m{i}"] for i in range(n)]
    sd = [z[f"sd{i}"] for i in range(n)]
    r_l, r_i = arr(M, "r_late", len(kb)), arr(M, "r_ini", len(kb))
    rm_l, rm_i = arr(M, "r_late_mean", len(kb)), arr(M, "r_ini_mean", len(kb))
    pr = {k: arr(M, k, res) for k in ("prof_r", "prof_rs", "prof_a", "prof_as",
                                      "prof_r_mean", "prof_rs_mean", "prof_a_mean", "prof_as_mean")}
    nlp = onp.asarray([m["nlp"] for m in M])
    acc = onp.asarray([m["accept"] for m in M])
    phase = [m["phase"] for m in M]
    n_smp = onp.asarray([m["n_sample"] for m in M])
    eps = onp.asarray([m["eps"] for m in M])
    n_warm = int(onp.sum([p == "warm" for p in phase]))
    xc = (onp.arange(res) + 0.5) * dx
    sig_prior = float(onp.std(tr_i))          # one slice of a prior draw: the std reference
    # per-slab running std / prior std, from the std slices (plane rms of the std map)
    std_prof = [onp.sqrt(onp.mean(s.astype(onp.float64) ** 2, axis=1)) / sig_prior for s in sd]

    ext = [0, box, 0, box]
    v_i = 2.5 * float(onp.std(tr_i))
    lo_l, hi_l = float(stretch(tr_l).min()), float(stretch(tr_l).max())
    sd_max = float(onp.percentile(sd[-1], 99.5)) if n_smp[-1] > 0 else 1.0
    sd_max = max(sd_max, 1e-3)
    # the data panel: observed footprint in the house stretch, unobserved region flat grey
    data_img = onp.where(w2d > 0.5, stretch(d_obs), onp.nan)

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    xs = [(M_L + c * (COL_W + GAP_X)) / W for c in range(4)]
    cw, ch = COL_W / W, COL_W / H
    y0 = (M_B + ROW3_H + 0.55 + GAP_Y + COL_W) / H
    y1 = (M_B + ROW3_H + 0.55 + GAP_Y) / H
    y2, h2 = M_B / H, ROW3_H / H
    ims = []

    def edge_lines(ax):
        for xe in (x_edge, 0.0, box):
            ax.axvline(xe, color=EDGE_C, ls="--", lw=1.0, alpha=0.75)

    titles0 = ["truth", "current state", "posterior mean", "posterior std"]
    row0 = [(tr_i, "RdBu_r", -v_i, v_i), (ic[0], "RdBu_r", -v_i, v_i),
            (icm[0], "RdBu_r", -v_i, v_i), (sd[0], "magma", 0.0, sd_max)]
    for c, (a, cm, lo, hi) in enumerate(row0):
        ax = fig.add_axes([xs[c], y0, cw, ch])
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi,
                       interpolation="nearest", aspect="auto")
        ax.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False,
                       labelleft=(c == 0))
        ax.minorticks_off()
        ax.set_title(titles0[c] + r"   $\delta_L$")
        edge_lines(ax)
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        if c == 3:
            cax = fig.add_axes([xs[3] + cw + 0.05 / W, y0, 0.12 / W, ch])
            cb = fig.colorbar(im, cax=cax)
            cb.set_label(r"std $\delta_L$", fontsize=9)
            cb.ax.tick_params(labelsize=8)
        ims.append(im)
    row1 = [(stretch(tr_l), SEQ, lo_l, hi_l), (stretch(fl[0]), SEQ, lo_l, hi_l),
            (stretch(ml[0]), SEQ, lo_l, hi_l), (data_img, SEQ, lo_l, hi_l)]
    lab1 = [r"truth   $\delta_g^{\,s}$", r"state   $\delta_g^{\,s}$", r"mean   $\delta_g^{\,s}$",
            r"data in the footprint"]
    for c, (a, cm, lo, hi) in enumerate(row1):
        ax = fig.add_axes([xs[c], y1, cw, ch])
        if c == 3:
            ax.set_facecolor("0.82")
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi,
                       interpolation="nearest", aspect="auto")
        ax.tick_params(which="both", direction="in", top=True, right=True, labelleft=(c == 0))
        ax.minorticks_off()
        ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax.text(0.035, 0.962, lab1[c], transform=ax.transAxes, ha="left", va="top", fontsize=11.5)
        edge_lines(ax)
        if c == 3:
            ax.text(x_edge / 2, 0.06 * box, "observed", ha="center", va="bottom", fontsize=10,
                    color="0.2", bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
            ax.text((x_edge + box) / 2, 0.5 * box, "unobserved", ha="center", va="center",
                    fontsize=10, color="0.3")
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        ims.append(im)

    G3 = 0.80
    pw3 = (W - M_L - M_R - 3 * G3) / 4.0
    x3 = [(M_L + c * (pw3 + G3)) / W for c in range(4)]
    ax_r, ax_a, ax_k, ax_t = [fig.add_axes([x3[c], y2, pw3 / W, h2]) for c in range(4)]
    for ax in (ax_r, ax_a):
        ax.set_xlim(0, box)
        ax.axvspan(x_edge, box, color="0.92", zorder=0)
        ax.axvline(x_edge, color=EDGE_C, ls="--", lw=1.0, alpha=0.75)
        ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_locator(AutoMinorLocator()); ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax_r.set_ylim(-0.25, 1.05); ax_r.set_ylabel(r"$r(x)$ vs truth, $\delta_L$ per slab")
    ax_r.axhline(0, color="k", alpha=0.3, lw=0.8); ax_r.axhline(1, color="k", alpha=0.3, lw=0.8)
    ax_a.set_ylim(0, 1.6); ax_a.set_ylabel(r"rms / rms$_{\rm truth}$ per slab")
    ax_a.axhline(1, color="k", alpha=0.3, lw=0.8)
    L = {}
    L["r_s"] = ax_r.plot([], [], color=C_INI, lw=1.1, alpha=0.8)[0]
    L["r_ss"] = ax_r.plot([], [], color=C_INI, lw=1.6, ls="--")[0]
    L["r_m"] = ax_r.plot([], [], color=C_MEAN_I, lw=2.4, alpha=0.9)[0]
    L["r_ms"] = ax_r.plot([], [], color="#c0392b", lw=2.2, ls="--")[0]
    L["a_s"] = ax_a.plot([], [], color=C_INI, lw=1.1, alpha=0.8)[0]
    L["a_m"] = ax_a.plot([], [], color=C_MEAN_I, lw=2.4, alpha=0.9)[0]
    L["a_sd"] = ax_a.plot([], [], color=C_STD, lw=2.0, ls="-.")[0]
    ax_r.legend(handles=[
        Line2D([0], [0], color=C_INI, lw=1.1, label="state, native"),
        Line2D([0], [0], color=C_INI, lw=1.6, ls="--", label=f"state, {win['prof_smooth']:g}-cell smooth"),
        Line2D([0], [0], color=C_MEAN_I, lw=2.4, label="mean, native"),
        Line2D([0], [0], color="#c0392b", lw=2.2, ls="--", label="mean, smooth"),
    ], frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.2, borderaxespad=0.4)
    ax_a.legend(handles=[
        Line2D([0], [0], color=C_INI, lw=1.1, label="state / truth"),
        Line2D([0], [0], color=C_MEAN_I, lw=2.4, label="mean / truth"),
        Line2D([0], [0], color=C_STD, lw=2.0, ls="-.", label="posterior std / prior std"),
    ], frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.2, borderaxespad=0.4)
    ax_k.set_xscale("log"); ax_k.set_xlim(kb[0], kb[-1])
    ax_k.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
    ax_k.tick_params(which="both", direction="in", top=True, right=True)
    ax_k.xaxis.set_minor_locator(LogLocator(subs="all", numticks=12))
    ax_k.xaxis.set_minor_formatter(NullFormatter()); ax_k.yaxis.set_minor_locator(AutoMinorLocator())
    ax_k.set_ylim(-0.12, 1.05); ax_k.set_ylabel(r"$r(k)$ vs truth, whole box")
    ax_k.axhline(1, color="k", alpha=0.3, lw=0.8); ax_k.axhline(0.5, color="k", ls="--", alpha=0.25, lw=0.8)
    L["k_ml"] = ax_k.plot([], [], color=C_MEAN_L, lw=3.2, alpha=0.9)[0]
    L["k_mi"] = ax_k.plot([], [], color=C_MEAN_I, lw=2.6, ls="--", alpha=0.9)[0]
    L["k_l"] = ax_k.plot([], [], color=C_LATE, lw=1.6)[0]
    L["k_i"] = ax_k.plot([], [], color=C_INI, lw=1.3, ls="--")[0]
    ax_k.legend(handles=[
        Line2D([0], [0], color=C_LATE, lw=1.6, label=r"state $\delta_g^{\,s}$"),
        Line2D([0], [0], color=C_INI, lw=1.3, ls="--", label=r"state $\delta_L$"),
        Line2D([0], [0], color=C_MEAN_L, lw=3.2, label=r"mean $\delta_g^{\,s}$"),
        Line2D([0], [0], color=C_MEAN_I, lw=2.6, ls="--", label=r"mean $\delta_L$"),
    ], frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.2, borderaxespad=0.4)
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
    sup = fig.suptitle("", fontsize=11.5, y=1.0 - 0.30 / H)
    hm = meta["hmc"]
    mass_txt = {"sandwich": "$M=I+TWT$ (footprint Fisher, PCG)",
                "regional": "$M=I+B_oF_oB_o+B_uF_uB_u$ (per-region Fisher, PCG)",
                "diag": "$M=1+F(k)$"}.get(win.get("mass", "sandwich"), win.get("mass", ""))
    if hm.get("block"):
        mass_txt += (f"\nwith unobserved-block updates every {hm['block']['every']} its "
                     f"($L_{{\\rm un}}$={hm['block']['n_leap']}, $\\epsilon_{{\\rm un}}$={hm['block']['eps_un_final']:.3f})")
    cap = (f"$L$={box:.0f} $h^{{-1}}$Mpc, RES={res}, $z=0$, HEFT RSD galaxies, $n_s$={meta['n_s_final']}, "
           f"$\\bar n$={meta['n_bar']:g} in the footprint $x<{x_edge:.0f}$ $h^{{-1}}$Mpc, unobserved beyond "
           f"(ATLAS: the mask is $N^{{-1}}(x)\\to 0$).  HMC in whitened real-space coordinates,\n"
           f"window-aware mass matrix {mass_txt}, $L_{{\\rm leap}}\\sim${hm['n_leap']}, "
           f"$\\epsilon$ dual-averaged over {hm['n_warm']} warm-up iterations, then frozen.\n"
           f"Chain starts at the windowed MAP inside the footprint and at an independent prior draw outside it.\n"
           f"Native {res}$^2$ px slices, no smoothing; asinh stretch on $\\delta_g^{{\\,s}}$ from the truth, "
           f"$\\pm 2.5\\,\\sigma$ linear on $\\delta_L$.  Dashed: the survey edges (the box is periodic).  "
           f"Trace: warm-up shaded, blue = accept, red x = reject.")
    fig.text(0.5, 0.12 / H, cap, ha="center", color="0.25", fontsize=8.4, linespacing=1.55)

    def update(i):
        ims[1].set_data(ic[i].T); ims[2].set_data(icm[i].T); ims[3].set_data(sd[i].T)
        ims[5].set_data(stretch(fl[i]).T); ims[6].set_data(stretch(ml[i]).T)
        L["r_s"].set_data(xc, pr["prof_r"][i]); L["r_ss"].set_data(xc, pr["prof_rs"][i])
        L["r_m"].set_data(xc, pr["prof_r_mean"][i]); L["r_ms"].set_data(xc, pr["prof_rs_mean"][i])
        L["a_s"].set_data(xc, pr["prof_a"][i]); L["a_m"].set_data(xc, pr["prof_a_mean"][i])
        L["a_sd"].set_data(xc, std_prof[i])
        L["k_l"].set_data(kb, r_l[i]); L["k_i"].set_data(kb, r_i[i])
        L["k_ml"].set_data(kb, rm_l[i]); L["k_mi"].set_data(kb, rm_i[i])
        cur.set_xdata([i, i])
        ph = "warm-up" if phase[i] == "warm" else "sampling"
        sup.set_text(f"HMC over the initial phases with a survey window — it {M[i]['it']} ({ph}),  "
                     f"$\\epsilon$={eps[i]:.3f},  {'accepted' if acc[i] else 'rejected'},  "
                     f"mean over {n_smp[i]} samples,   $-\\ln P$ = {nlp[i]:.4e}")
        return [*ims, *L.values(), cur]

    out = OUTDIR / f"heft_hmc_window_explore_res{res}_L{box:.0f}{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=FPS, dpi=DPI)
    print(f"saved {out}  ({n} frames, {int(W*DPI)}x{int(H*DPI)} px)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=DPI)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
