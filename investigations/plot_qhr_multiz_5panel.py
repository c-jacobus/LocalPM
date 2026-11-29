"""T(k) and r(k) of the UPGRADED forward model vs Quijote at five redshifts, in the KALEIDO 5-panel format (2026-11-18, user: "For our
upgraded forward model, make figures showing the T(k) and r(k) vs Quijote 2x for 256^3 1x and 2x, 512 1x and 2x, and 1024^3. Make this in
the same formats as KALEIDO/ Pk_5panel and xcorr_5panel, with 512 1x in the largest panel vs 2LPT dashed lines, color the redshifts with a
red-->black cmap").

Truth: Quijote latin_hypercube_HR sim 0 ("Quijote 2x": 1024^3 particles in 1 Gpc/h, its own cosmology), snapshots z = 3, 2, 1, 0.5, 0,
CIC on its native 1024^3 grid with the window divided out (quijote_hr_matched_forward.py truth / truthz). Model: the upgraded forward
(QH_PHYS=diffpm, convf, CIC long-range source, open tiles from 2LPT at a = 0.1; 8 steps at the 1x mesh, 16 at 2x) on the SAME sim's phases
at 256^3, 512^3 and 1024^3 per Gpc/h, each deposited on its OWN grid. Comparison (CLAUDE.md): the truth's modes restricted to each grid's
band by exact Fourier truncation (Nyquist planes dropped); P and the cross power summed over each k bin FIRST, then the ratios.
2LPT reference (dashed, main panel): the same 512^3 psi_1 / psi_2 at a = 1 / (1 + z) through driver.initial_state (`lpt` stage).

    python plot_qhr_multiz_5panel.py spectra   (CPU)  -> results/qhr_multiz_tk_rk.npz (+ .json with the absolute checks)
    python plot_qhr_multiz_5panel.py plot             -> figures/diffpm_Tk_5panel.{pdf,png}, figures/diffpm_xcorr_5panel.{pdf,png}"""
import json
import os
import sys
from pathlib import Path

import numpy as np

D = Path("/pscratch/sd/c/cjacobus/hyppm_runs/quijote_hr_matched/0")
REPO = Path(__file__).resolve().parents[1]
# PLOT_NP=12 (2026-11-18, user: "try also 512 and 256 at 12 steps"): the 256 / 512 configurations at 12 steps (1x and 2x mesh); 1024 stays at 8
NPV = os.environ.get("PLOT_NP", "")
VSUF = f"_np{NPV}" if NPV else ""
OUTN = REPO / "results" / f"qhr_multiz_tk_rk{VSUF}.npz"
BOX = 1000.0
ZS = [3.0, 2.0, 1.0, 0.5, 0.0]
# (key, RES, tag of the run without the z / physics suffixes, panel label)
CFG = [("512_1x", 512, "b16_g16_r512_np8_convf_lp2", r"$512^3$, $1\times$ mesh, 8 steps"),
       ("256_1x", 256, "b8_g8_r256_np8_convf_c128_lp2", r"$256^3$, $1\times$ mesh" + "\n" + "8 steps"),
       ("256_2x", 256, "b8_g8_r256_mf2_np16_convf_c128_lp2", r"$256^3$, $2\times$ mesh" + "\n" + "16 steps"),
       ("512_2x", 512, "b16_g16_r512_mf2_np16_convf_lp2", r"$512^3$, $2\times$ mesh" + "\n" + "16 steps"),
       ("1024_1x", 1024, "b24_g16_np8_convf_c512_lp2", r"$1024^3$, $1\times$ mesh" + "\n" + "8 steps")]
if NPV:
    _n = NPV
    _np = "" if _n == "12" else f"_np{_n}"                 # quijote_hr_matched_forward.tag omits _np at its old default of 12 steps
    CFG = [("512_1x", 512, f"b16_g16_r512{_np}_convf_lp2", rf"$512^3$, $1\times$ mesh, {_n} steps"),
           ("256_1x", 256, f"b8_g8_r256{_np}_convf_c128_lp2", r"$256^3$, $1\times$ mesh" + "\n" + f"{_n} steps"),
           ("256_2x", 256, f"b8_g8_r256_mf2{_np}_convf_c128_lp2", r"$256^3$, $2\times$ mesh" + "\n" + f"{_n} steps"),
           ("512_2x", 512, f"b16_g16_r512_mf2{_np}_convf_lp2", r"$512^3$, $2\times$ mesh" + "\n" + f"{_n} steps"),
           CFG[4]]

# Production cost per Gpc^3/h^3 (2026-11-18, user: "add the times per Gpc on these panels"): warm forward / gradient of the PRODUCTION tile
# (lightcone_hmc_mosaic, open tile, FFT-free three-level IC + N-body + Hermite crossing, DM output, IC gradient included), one A100-80GB,
# the fastest measured tile per configuration, divided by the tile's core volume. Records: results/bench_lc_chunk*_full_diffpm_*.json
# (DIFFPM_DESIGN.md 7.3); 1024 per Gpc/h: bench_lc_chunk512_full_diffpm_n1024_c512_mf1_none.json (measured for this figure).
# NOT the harness runs' times (periodic test harness, spectral LPT inputs, one or four GPUs).
COST = {"512_1x": ("bench_lc_chunk512_full_diffpm_n512_c512_mf1_none.json", 1.0),
        "512_2x": ("bench_lc_chunk256_full_diffpm_n512_c256_mf2_none.json", 0.125),
        "256_1x": ("bench_lc_chunk512_full_diffpm_n256_c512_mf1_none.json", 8.0),
        "256_2x": ("bench_lc_chunk256_full_diffpm_n256_c256_mf2_none.json", 1.0),
        "1024_1x": ("bench_lc_chunk512_full_diffpm_n1024_c512_mf1_none.json", 0.125)}   # open tile, convf, G = B = 32 (31.25 Mpc/h)
if NPV:
    COST.update({"512_1x": (f"bench_lc_chunk512_full_diffpm_n512_c512_mf1_none_np{NPV}.json", 1.0),
                 "512_2x": (f"bench_lc_chunk256_full_diffpm_n512_c256_mf2_none_np{NPV}.json", 0.125),
                 "256_1x": (f"bench_lc_chunk512_full_diffpm_n256_c512_mf1_none_np{NPV}.json", 8.0),
                 "256_2x": (f"bench_lc_chunk256_full_diffpm_n256_c256_mf2_none_np{NPV}.json", 1.0)})


def cost_line(key):
    """"fwd / grad: a / b s per Gpc^3" from the production benchmark record, or '' if it is missing."""
    if COST.get(key) is None:
        return ""
    f, vol = COST[key]
    p = REPO / "results" / f
    if not p.exists():
        return ""
    r = json.load(open(p))
    tf, tg = r.get("t_forward_warm"), r.get("t_gradient_warm")
    if tf is None or tg is None:
        return ""
    return rf"{tf / vol:.2g} / {tg / vol:.2g} s per Gpc$^3$"


def zsuf(z):
    return f"_z{z:g}" if z > 0 else ""


def run_file(tag, res, z):
    """the run's density: its tag puts _z before the physics suffix (quijote_hr_matched_forward.tag order: ... _lp2 ... _z _dpm)."""
    return D / f"delta_model_{tag}{zsuf(z)}_dpm_{res}.npy"


def absolute(d):
    d = d.astype(np.float64)
    s = d.std()
    return dict(sigma=float(s), skew=float(((d - d.mean()) ** 3).mean() / s ** 3), max=float(d.max()), frac_gt_10=float((d > 10).mean()))


def sub_modes(A, m, n):
    """the n^3 grid's band of an m^3 rfft (exact Fourier truncation; values scaled to the n^3 grid's FFT normalisation), Nyquist planes zeroed."""
    if n == m:
        B = A.copy()
    else:
        i = np.r_[0:n // 2, m - n // 2:m]
        B = A[i][:, i][:, :, :n // 2 + 1] * (n / m) ** 3
    B[n // 2], B[:, n // 2], B[:, :, n // 2] = 0.0, 0.0, 0.0
    return B


def kbins(n):
    k1 = 2 * np.pi * np.fft.fftfreq(n, BOX / n)
    kz = 2 * np.pi * np.fft.rfftfreq(n, BOX / n)
    K = np.sqrt(k1[:, None, None] ** 2 + k1[None, :, None] ** 2 + kz[None, None, :] ** 2).astype(np.float32)
    w = np.full(K.shape, 2.0, np.float32)
    w[..., 0] = 1.0
    w[..., -1] = 1.0
    return K, w


EDGES = np.geomspace(2 * np.pi / BOX * 0.99, 3.3, 61)


def binned(A, Bt, n):
    """k-binned (k_mean, P_A, P_B, P_AB) on the n^3 grid, bins inside k_Nyq only, power summed per bin first."""
    K, w = kbins(n)
    kny = np.pi * n / BOX
    idx = np.digitize(K, EDGES) - 1
    ok = (K > 0) & (K < kny) & (idx >= 0) & (idx < len(EDGES) - 1)
    idx, wk, Kk = idx[ok], w[ok], K[ok]
    a, b = A[ok], Bt[ok]
    nb = len(EDGES) - 1
    cnt = np.bincount(idx, wk, nb)
    km = np.bincount(idx, wk * Kk, nb)
    pa = np.bincount(idx, wk * abs(a) ** 2, nb)
    pb = np.bincount(idx, wk * abs(b) ** 2, nb)
    x = np.bincount(idx, wk * (a * b.conj()).real, nb)
    g = cnt > 0
    return km[g] / cnt[g], pa[g], pb[g], x[g], cnt[g]


def spectra():
    out, meta = {}, dict(truth={}, model={}, lpt={}, missing=[])
    for z in ZS:
        T = np.fft.rfftn(np.load(D / f"delta_true_1024{zsuf(z)}.npy").astype(np.float64))
        meta["truth"][f"{z:g}"] = absolute(np.load(D / f"delta_true_1024{zsuf(z)}.npy", mmap_mode="r")[::2, ::2, ::2])
        Tsub = {n: sub_modes(T, 1024, n) for n in (256, 512, 1024)}
        del T
        for key, res, tag, _ in CFG:
            f = run_file(tag, res, z)
            if not f.exists():
                meta["missing"].append(str(f)); print("missing", f, flush=True); continue
            dm = np.load(f)
            meta["model"][f"{key}_z{z:g}"] = absolute(dm)
            k, pm, pt, x, nm = binned(np.fft.rfftn(dm.astype(np.float64)), Tsub[res], res)
            out[f"{key}__z{z:g}__k"], out[f"{key}__z{z:g}__T"] = k, np.sqrt(pm / pt) - 1
            out[f"{key}__z{z:g}__r"], out[f"{key}__z{z:g}__nmodes"] = x / np.sqrt(pm * pt), nm
            del dm
        f = D / f"delta_lpt_512{zsuf(z)}_dpm.npy"
        if f.exists():
            dl = np.load(f)
            meta["lpt"][f"z{z:g}"] = absolute(dl)
            k, pm, pt, x, _ = binned(np.fft.rfftn(dl.astype(np.float64)), Tsub[512], 512)
            out[f"lpt512__z{z:g}__k"], out[f"lpt512__z{z:g}__T"], out[f"lpt512__z{z:g}__r"] = k, np.sqrt(pm / pt) - 1, x / np.sqrt(pm * pt)
        else:
            meta["missing"].append(str(f))
        print(f"z = {z:g} done", flush=True)
    np.savez(OUTN, **out)
    OUTN.with_suffix(".json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


def plot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.gridspec import GridSpec
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 11,
                         "xtick.labelsize": 12, "ytick.labelsize": 12, "xtick.direction": "in", "ytick.direction": "in",
                         "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2})
    S = np.load(OUTN)
    cmap = LinearSegmentedColormap.from_list("white_red_black", ["#ffffff", "#d7191c", "#000000"])
    colors = cmap(np.linspace(0.2, 0.95, len(ZS)))         # z = 3 light (kept off pure white) -> red at z = 1 -> near-black at z = 0
    ZL = [f"{z:g}" if z != int(z) else f"{z:.1f}" for z in ZS]
    SMALL = [[CFG[1], CFG[2]], [CFG[3], CFG[4]]]           # 256 1x | 256 2x  /  512 2x | 1024 1x
    XLIM = (1e-2, 1.0)

    def layout():
        g_r, Bm = 0.06, 0.08
        FIG_H = 4.5
        FIG_W = (4 + 5 * g_r) / (2 + g_r) * FIG_H
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
        gs = GridSpec(3, 5, figure=fig, height_ratios=[1, g_r, 1], width_ratios=[2 + g_r, 3 * g_r, 1, g_r, 1], hspace=0, wspace=0,
                      left=Bm, right=1 - Bm, top=1 - Bm, bottom=Bm)
        ax_main = fig.add_subplot(gs[0:3, 0])
        ax_h = np.empty((2, 2), dtype=object)
        ax_h[0, 0], ax_h[0, 1] = fig.add_subplot(gs[0, 2]), fig.add_subplot(gs[0, 4])
        ax_h[1, 0], ax_h[1, 1] = fig.add_subplot(gs[2, 2]), fig.add_subplot(gs[2, 4])
        return fig, ax_main, ax_h

    def has(key, z):
        return f"{key}__z{z:g}__k" in S.files

    def finish(fig, ax_main, ax_h, ylab_small, title, fname):
        for c in range(2):
            ax_h[1, c].tick_params(axis="x", labelbottom=True)
            ax_h[1, c].set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$", fontsize=11)
        for r in range(2):
            ax = ax_h[r, 1]
            ax.yaxis.set_label_position("right")
            ax.tick_params(axis="y", which="both", labelright=True, labelleft=False, right=True, left=True)
            ax.set_ylabel(ylab_small, fontsize=11)
        fig.canvas.draw()
        for r in range(2):
            plt.setp(ax_h[r, 1].get_yticklabels(), rotation=90, va="center")
        bb_tl = ax_main.get_position()
        hyp_y = ax_main.title.get_window_extent(fig.canvas.get_renderer()).y0 / fig.bbox.height
        fig.text(bb_tl.x0, hyp_y, title, ha="left", va="bottom", fontsize=14, fontfamily="serif")
        for ext in ("pdf", "png"):
            plt.savefig(REPO / "figures" / f"{fname}.{ext}", bbox_inches="tight", dpi=300)
        plt.close(fig)
        print("saved", REPO / "figures" / f"{fname}.{{pdf,png}}")

    # ------------------------------------------------------------------ T(k)
    fig, ax_main, ax_h = layout()
    FID_YLIM, FID_YTICKS, HYP_YTICKS = (-0.15, 0.08), [-0.10, -0.05, 0.00, 0.05], [-0.10, 0.00]

    def deco_T(ax, xticks, yticks):
        ax.axhline(0.0, color="k", linestyle="-", alpha=0.35, linewidth=0.8)
        ax.axhline(0.01, color="grey", linestyle="--", alpha=0.55, linewidth=0.6)
        ax.axhline(-0.01, color="grey", linestyle="--", alpha=0.55, linewidth=0.6)
        ax.set_xscale("log"); ax.set_xlim(XLIM); ax.set_ylim(FID_YLIM)
        ax.set_xticks(xticks); ax.set_yticks(yticks)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_box_aspect(1)
    for i, z in enumerate(ZS):
        if has("lpt512", z):
            ax_main.semilogx(S[f"lpt512__z{z:g}__k"], S[f"lpt512__z{z:g}__T"], color=colors[i], linewidth=1.5, linestyle="--", alpha=0.5)
        if has("512_1x", z):
            ax_main.semilogx(S[f"512_1x__z{z:g}__k"], S[f"512_1x__z{z:g}__T"], color=colors[i], linewidth=2.0, linestyle="-")
    deco_T(ax_main, [1e-2, 1e-1, 1e0], FID_YTICKS)
    ax_main.set_ylabel(r"$\Delta T/T \equiv \sqrt{P_{\mathrm{Ours}}(k)\,/\,P_{\mathrm{Quijote\,HR}}(k)}\,-\,1$")
    ax_main.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
    ax_main.text(0.05, 0.95, CFG[0][3] + "\n" + cost_line(CFG[0][0]), transform=ax_main.transAxes, ha="left", va="top", fontsize=11, linespacing=1.4)
    plt.setp(ax_main.get_yticklabels(), rotation=90, va="center")
    leg_z = ax_main.legend(handles=[Line2D([0], [0], color=colors[i], linewidth=2.0, label=rf"$z = {ZL[i]}$") for i in range(len(ZS))],
                           frameon=False, loc="lower left", fontsize=10)
    ax_main.add_artist(leg_z)
    ax_main.legend(handles=[Line2D([0], [0], color="k", linestyle="-", lw=2.0, label="Ours"),
                            Line2D([0], [0], color="grey", linestyle="--", lw=1.5, alpha=0.7, label="2LPT")],
                   frameon=False, loc="center left", fontsize=10)
    for r in range(2):
        for c in range(2):
            key, _, _, lab = SMALL[r][c]
            lab = lab + ("\n" + cost_line(key) if cost_line(key) else "")
            ax = ax_h[r, c]
            for i, z in enumerate(ZS):
                if has(key, z):
                    ax.plot(S[f"{key}__z{z:g}__k"], S[f"{key}__z{z:g}__T"], color=colors[i], linewidth=2.0, linestyle="-")
            deco_T(ax, [1e-1, 1e0], HYP_YTICKS)
            ax.tick_params(axis="both", labelbottom=False, labelleft=False, labelright=False, labeltop=False)
            ax.text(0.05, 0.05, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, linespacing=1.4)
    finish(fig, ax_main, ax_h, r"$\Delta T/T$", "Density Power Spectrum", "diffpm_Tk_5panel" + VSUF)

    # ------------------------------------------------------------------ r(k)
    fig, ax_main, ax_h = layout()
    YLIM, ERR_REF = (0.945, 1.005), 0.99

    def deco_r(ax, xticks, yticks):
        ax.axhline(1.0, color="k", linestyle="-", alpha=0.3, linewidth=0.8)
        ax.axhline(ERR_REF, color="grey", linestyle="--", alpha=0.7, linewidth=0.6)
        ax.set_xscale("log"); ax.set_xlim(XLIM); ax.set_ylim(YLIM)
        ax.set_xticks(xticks); ax.set_yticks(yticks)
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.set_box_aspect(1)
    for i, z in enumerate(ZS):
        if has("512_1x", z):
            ax_main.semilogx(S[f"512_1x__z{z:g}__k"], S[f"512_1x__z{z:g}__r"], color=colors[i], linewidth=2.0, linestyle="-")
        if has("lpt512", z):
            ax_main.semilogx(S[f"lpt512__z{z:g}__k"], S[f"lpt512__z{z:g}__r"], color=colors[i], linewidth=1.5, linestyle="--", alpha=0.5)
    deco_r(ax_main, [1e-2, 1e-1, 1e0], [0.95, 0.96, 0.97, 0.98, 0.99, 1.0])
    ax_main.set_ylabel(r"$r(k) \equiv P_{\times}(k)\,/\,\sqrt{P_{\mathrm{Quijote\,HR}}(k)\,P_{\mathrm{Ours}}(k)}$")
    ax_main.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
    ax_main.text(0.05, 0.05, CFG[0][3] + "\n" + cost_line(CFG[0][0]), transform=ax_main.transAxes, ha="left", va="bottom", fontsize=11, linespacing=1.4)
    plt.setp(ax_main.get_yticklabels(), rotation=90, va="center")
    leg_z = ax_main.legend(handles=[Line2D([0], [0], color=colors[i], marker="s", linestyle="None", markersize=6, label=rf"$z = {ZL[i]}$")
                                    for i in range(len(ZS))], frameon=False, loc="center left", fontsize=10)
    ax_main.add_artist(leg_z)
    ax_main.legend(handles=[Line2D([0], [0], color="k", linestyle="-", lw=2.0, label="Ours"),
                            Line2D([0], [0], color="grey", linestyle="--", lw=1.5, alpha=0.7, label="2LPT")],
                   frameon=False, loc=(0.04, 0.2), fontsize=10)
    for r in range(2):
        for c in range(2):
            key, _, _, lab = SMALL[r][c]
            lab = lab + ("\n" + cost_line(key) if cost_line(key) else "")
            ax = ax_h[r, c]
            for i, z in enumerate(ZS):
                if has(key, z):
                    ax.semilogx(S[f"{key}__z{z:g}__k"], S[f"{key}__z{z:g}__r"], color=colors[i], linewidth=2.0, linestyle="-")
            deco_r(ax, [1e-1, 1e0], [0.95, 0.99])
            ax.tick_params(axis="both", labelbottom=False, labelleft=False, labelright=False, labeltop=False)
            ax.text(0.05, 0.05, lab, transform=ax.transAxes, ha="left", va="bottom", fontsize=9, linespacing=1.4)
    finish(fig, ax_main, ax_h, r"$r(k)$", "Density Cross Correlation", "diffpm_xcorr_5panel" + VSUF)


if __name__ == "__main__":
    dict(spectra=spectra, plot=plot)[sys.argv[1]]()
