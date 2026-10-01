"""MAP fit vs posterior mean for `heft_hmc_phases.py`, with their spectral ratios.

    row 0   delta_L:   truth | MAP | posterior mean | posterior std per cell (from the saved states)
    row 1   delta_g^s: truth | MAP | posterior-predictive mean (mean of the states' forwards) | MAP - mean
    row 2   P/P_true (MAP, mean; initial and late)  |  r(k) (same)  |  mean vs MAP: P_mean/P_MAP, r(mean, MAP)
            + the posterior variance fraction per k (P of the state-minus-mean residual in whitened
              units: 1 where the data say nothing, -> 0 where they fix the mode)

Every spectral quantity is shell-aggregated first and ratioed after (standing rule), on the run's
own 22 geometric k-bins. Native slices, no smoothing.

Usage: python3 heft_hmc_map_vs_mean.py <run_dir> [tag]   -> results/heft_hmc_map_vs_mean_res<RES>_L<BOX><tag>.png
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import AutoMinorLocator, LogLocator, NullFormatter

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else "/pscratch/sd/c/cjacobus/hyppm_runs/hmc_phases_res128")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"
SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
C_MAP, C_MEAN, C_MAP_I, C_MEAN_I, C_VAR = "#1b529a", "#eb6834", "#7fb3e6", "#f4a97f", "#1baf7a"
DPI = 200
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm", "axes.labelsize": 13, "axes.titlesize": 12.5,
    "legend.fontsize": 9.5, "xtick.labelsize": 10.5, "ytick.labelsize": 10.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.linewidth": 1.1, "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a)


def kgrid(res, box):
    kf = 2 * onp.pi / box
    kx = onp.fft.fftfreq(res, d=1.0 / res) * kf
    kz = onp.fft.rfftfreq(res, d=1.0 / res) * kf
    return onp.sqrt(kx[:, None, None] ** 2 + kx[None, :, None] ** 2 + kz[None, None, :] ** 2)


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    hist = json.loads((SRC / "history.json").read_text())
    res, box = meta["res"], meta["boxsize"]
    kmag = kgrid(res, box)
    w_H = onp.full(kmag.shape, 2.0); w_H[..., 0] = 1.0; w_H[..., -1] = 1.0
    kb_cen = onp.asarray(meta["kb_cen"])
    k_corner = meta["k_corner"]
    kb_edges = onp.geomspace(2 * onp.pi / box * 0.999, onp.sqrt(3.0) * k_corner * 1.001, 23)
    kb_idx = onp.digitize(kmag.ravel(), kb_edges) - 1
    ok = (kb_idx >= 0) & (kb_idx < 22)
    kb_i, kb_w = kb_idx[ok], w_H.ravel()[ok]
    kb_n = onp.bincount(kb_i, weights=kb_w, minlength=22)

    def spec(a):
        return onp.fft.rfftn(onp.asarray(a, dtype=onp.float64)).ravel()[ok]

    def pk(a_hat):
        return onp.bincount(kb_i, weights=kb_w * onp.abs(a_hat) ** 2, minlength=22)

    def ratios(a_hat, b_hat):
        pa, pb = pk(a_hat), pk(b_hat)
        xr = onp.bincount(kb_i, weights=kb_w * onp.real(a_hat * onp.conj(b_hat)), minlength=22)
        good = (kb_n > 0) & (pa > 0) & (pb > 0)
        pr = onp.where(good, pa / onp.where(pb > 0, pb, 1), onp.nan)
        rr = onp.where(good, xr / onp.sqrt(onp.where(good, pa * pb, 1)), onp.nan)
        return pr, rr

    dL_t, dL_m, dL_p = (onp.load(SRC / f"dL_{k}.npy") for k in ("true", "map", "mean"))
    L_t, L_m, L_p = (onp.load(SRC / f"late_{k}.npy") for k in ("true", "map", "mean"))
    n_warm = hist["n_warm"]
    files = sorted((SRC / "samples").glob("dL3d_*.npy"))
    smp = [f for f in files if int(f.stem.split("_")[1]) >= n_warm]
    # per-cell posterior std of delta_L and the whitened residual spectrum, from the saved
    # accepted states (sampling phase only)
    acc = onp.zeros(dL_t.shape); acc2 = onp.zeros(dL_t.shape)
    P_res = onp.zeros(22)
    P_true_s = None
    for f in smp:
        a = onp.load(f).astype(onp.float64)
        acc += a; acc2 += a * a
        P_res += pk(spec(a - dL_p))
    n_s = max(len(smp), 1)
    std_map = onp.sqrt(onp.maximum(acc2 / n_s - (acc / n_s) ** 2, 0.0))
    P_res /= n_s
    # prior power per bin in the same units: the truth is a prior draw, so P_true(k)-binned is
    # one realization of it; use the smooth mean over the bin of |truth|^2 as the reference
    P_prior = pk(spec(dL_t))
    var_frac = onp.where(kb_n > 0, P_res / onp.where(P_prior > 0, P_prior, 1), onp.nan)

    T_i, M_i, P_i = spec(dL_t), spec(dL_m), spec(dL_p)
    T_l, M_l, P_l = spec(L_t), spec(L_m), spec(L_p)
    pr_mi, r_mi = ratios(M_i, T_i); pr_pi, r_pi = ratios(P_i, T_i)
    pr_ml, r_ml = ratios(M_l, T_l); pr_pl, r_pl = ratios(P_l, T_l)
    pr_pm, r_pm = ratios(P_i, M_i); pr_pml, r_pml = ratios(P_l, M_l)

    zc = res // 2
    ext = [0, box, 0, box]
    v_i = 2.5 * float(onp.std(dL_t))
    lo_l, hi_l = float(stretch(L_t).min()), float(stretch(L_t).max())
    W = 13.0
    M_L, M_R, GX = 0.85, 0.85, 0.28
    CW = (W - M_L - M_R - 3 * GX) / 4.0
    M_T, GY, R3, M_B = 0.75, 0.32, 2.6, 1.05
    H = M_T + 2 * CW + GY + 0.5 + R3 + M_B
    fig = plt.figure(figsize=(W, H), dpi=DPI)
    xs = [(M_L + c * (CW + GX)) / W for c in range(4)]
    cw, ch = CW / W, CW / H
    y0 = (M_B + R3 + 0.5 + GY + CW) / H
    y1 = (M_B + R3 + 0.5 + GY) / H
    row0 = [("truth", dL_t[:, :, zc], "RdBu_r", -v_i, v_i),
            ("MAP", dL_m[:, :, zc], "RdBu_r", -v_i, v_i),
            (f"posterior mean ({n_s} samples)", dL_p[:, :, zc], "RdBu_r", -v_i, v_i),
            ("posterior std per cell", std_map[:, :, zc], "magma", 0.0, float(onp.percentile(std_map, 99.5)))]
    for c, (t, a, cm, lo, hi) in enumerate(row0):
        ax = fig.add_axes([xs[c], y0, cw, ch])
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi,
                       interpolation="nearest", aspect="auto")
        ax.set_title(t + r"   $\delta_L$"); ax.minorticks_off()
        ax.tick_params(which="both", direction="in", top=True, right=True, labelbottom=False,
                       labelleft=(c == 0))
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        if c == 3:
            cax = fig.add_axes([xs[3] + cw + 0.06 / W, y0, 0.14 / W, ch])
            cb = fig.colorbar(im, cax=cax); cb.set_label(r"std $\delta_L$", fontsize=9)
    diff = (L_m - L_p)[:, :, zc]
    vd = 2.5 * float(onp.std(diff))
    row1 = [("truth", stretch(L_t[:, :, zc]), SEQ, lo_l, hi_l),
            ("MAP", stretch(L_m[:, :, zc]), SEQ, lo_l, hi_l),
            ("posterior-predictive mean", stretch(L_p[:, :, zc]), SEQ, lo_l, hi_l),
            ("MAP $-$ mean", diff, "RdBu_r", -vd, vd)]
    for c, (t, a, cm, lo, hi) in enumerate(row1):
        ax = fig.add_axes([xs[c], y1, cw, ch])
        im = ax.imshow(a.T, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi,
                       interpolation="nearest", aspect="auto")
        ax.text(0.035, 0.962, t + r"   $\delta_g^{\,s}$", transform=ax.transAxes, ha="left",
                va="top", fontsize=11.5)
        ax.minorticks_off(); ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True, labelleft=(c == 0))
        if c == 0:
            ax.set_ylabel(r"$y \quad [h^{-1}\,\mathrm{Mpc}]$")
        if c == 3:
            cax = fig.add_axes([xs[3] + cw + 0.06 / W, y1, 0.14 / W, ch])
            cb = fig.colorbar(im, cax=cax); cb.set_label(r"$\delta_g^{\,s}$", fontsize=9)

    y2, h2 = M_B / H, R3 / H
    G3 = 0.85
    pw = (W - M_L - M_R - 2 * G3) / 3.0 / W
    axes = [fig.add_axes([(M_L + c * (pw * W + G3)) / W, y2, pw, h2]) for c in range(3)]
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(kb_cen[0], kb_cen[-1])
        ax.set_xlabel(r"$k \quad [h\,\mathrm{Mpc}^{-1}]$")
        ax.tick_params(which="both", direction="in", top=True, right=True)
        ax.xaxis.set_minor_locator(LogLocator(subs="all", numticks=12))
        ax.xaxis.set_minor_formatter(NullFormatter()); ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.axvline(k_corner, color="k", ls=":", lw=0.9, alpha=0.5)
    a = axes[0]
    a.plot(kb_cen, pr_ml, color=C_MAP, lw=2.0, label=r"MAP, $\delta_g^{\,s}$")
    a.plot(kb_cen, pr_pl, color=C_MEAN, lw=2.0, label=r"mean, $\delta_g^{\,s}$")
    a.plot(kb_cen, pr_mi, color=C_MAP_I, lw=1.6, ls="--", label=r"MAP, $\delta_L$")
    a.plot(kb_cen, pr_pi, color=C_MEAN_I, lw=1.6, ls="--", label=r"mean, $\delta_L$")
    a.plot(kb_cen, var_frac, color=C_VAR, lw=1.8, ls="-.", label=r"posterior var / prior var ($\delta_L$)")
    a.axhline(1, color="k", alpha=0.3, lw=0.8); a.set_ylim(0, 1.3); a.set_ylabel(r"$P/P_{\rm true}$")
    a.legend(frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.25)
    a = axes[1]
    a.plot(kb_cen, r_ml, color=C_MAP, lw=2.0); a.plot(kb_cen, r_pl, color=C_MEAN, lw=2.0)
    a.plot(kb_cen, r_mi, color=C_MAP_I, lw=1.6, ls="--"); a.plot(kb_cen, r_pi, color=C_MEAN_I, lw=1.6, ls="--")
    a.axhline(1, color="k", alpha=0.3, lw=0.8); a.axhline(0.5, color="k", ls="--", alpha=0.25, lw=0.8)
    a.set_ylim(-0.12, 1.05); a.set_ylabel(r"$r(k)$ vs truth")
    a = axes[2]
    a.plot(kb_cen, pr_pm, color=C_MAP, lw=2.0, label=r"$P_{\rm mean}/P_{\rm MAP}$, $\delta_L$")
    a.plot(kb_cen, pr_pml, color=C_MEAN, lw=2.0, label=r"$P_{\rm mean}/P_{\rm MAP}$, $\delta_g^{\,s}$")
    a.plot(kb_cen, r_pm, color=C_MAP_I, lw=1.6, ls="--", label=r"$r$(mean, MAP), $\delta_L$")
    a.plot(kb_cen, r_pml, color=C_MEAN_I, lw=1.6, ls="--", label=r"$r$(mean, MAP), $\delta_g^{\,s}$")
    a.axhline(1, color="k", alpha=0.3, lw=0.8); a.set_ylim(-0.12, 1.3); a.set_ylabel("posterior mean vs MAP")
    a.legend(frameon=False, loc="lower left", handlelength=1.8, labelspacing=0.25)

    hm = meta["hmc"]
    fig.suptitle(f"MAP fit vs posterior mean — HMC over the initial phases, $L$={box:.0f} $h^{{-1}}$Mpc, "
                 f"RES={res}, $z=0$, HEFT RSD galaxies ($\\bar n$={meta['n_bar']:g})", fontsize=13.5,
                 y=1.0 - 0.28 / H)
    map_cos = " / ".join(f"{c:+.3f}" for c in hm["map_cos"])
    last = [m for m in meta["meta"] if "cos_mean" in m]
    mean_cos = " / ".join(f"{c:+.3f}" for c in last[-1]["cos_mean"]) if last else "n/a"
    fig.text(0.5, 0.12 / H,
             f"{hm['n_iters']} HMC iterations ({hm['n_warm']} warm-up), accept {hm['accept_sampling']:.2f} in "
             f"sampling, $\\epsilon$={hm['eps_final']:.3f}, $L_{{\\rm leap}}\\sim${hm['n_leap']}; {n_s} states in "
             f"the mean.  Dotted: axis Nyquist.\ncos($\\Delta\\phi$) by shell — MAP: {map_cos};   "
             f"posterior mean: {mean_cos}",
             ha="center", color="0.25", fontsize=8.8, linespacing=1.6)
    out = OUTDIR / f"heft_hmc_map_vs_mean_res{res}_L{box:.0f}{TAG}.png"
    fig.savefig(out, dpi=DPI)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
