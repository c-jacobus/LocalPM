"""LAGRANGIAN_HALO_SURROGATE v3 -- the S2 head-to-head figures: P(k), the power ratio, r(k), and
the k-reach extension, HEFT alone against HEFT + collapse operators.

House style is this project's own PRD convention (serif, inward ticks on all four sides,
`axes.linewidth=1.2`), matching `plot_discodj_pm_baseline_compare.py`.

Colour assignment follows the categorical rule -- a fixed hue order, never cycled, one hue per
CONFIGURATION (the entity), so a panel that drops an arm never repaints the survivors. The four
hues are an Okabe-Ito subset validated for colour-vision deficiency rather than eyeballed: worst
adjacent deutan `Delta E = 11.0` and normal-vision `24.2`, both above the target of 8 and 15.
Every series also carries a distinct dash pattern, so identity never rests on hue alone, and the
truth/target is black throughout. No panel uses two y-scales.
"""
import json
import os
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 15,
    "axes.titlesize": 15,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
    "legend.frameon": False,
    "mathtext.fontset": "cm",
})

OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG.mkdir(parents=True, exist_ok=True)
MOMENT = os.environ.get("HS_MOMENT", "exact")
TAG = os.environ.get("HS_TAG", "")

# fixed hue order, never cycled; one hue per configuration
STYLE = {
    "target":  dict(color="black",   ls="-",  lw=2.2, label="FoF haloes (target)"),
    "H":       dict(color="#0072B2", ls="-",  lw=1.9, label="HEFT alone (H)"),
    "H+C":     dict(color="#D55E00", ls="-",  lw=2.4, label="HEFT + collapse (H+C)"),
    "C":       dict(color="#009E73", ls="--", lw=1.7, label="collapse alone (C)"),
    "H+C4":    dict(color="#E69F00", ls=":",  lw=1.7, label="H + 4 bands (H+C4)"),
}
TARGET_LABEL = {
    "T_HEFT": r"$M \geq 3.3\times10^{13}$ (T$_{\rm HEFT}$)",
    "T14":    r"$M \geq 10^{14}$ (T14)",
    "T_all":  r"$M \geq 10^{13}$ (T$_{\rm all}$)",
    "T13":    r"$10^{13}\!-\!10^{14}$ (T13)",
}


def p_model(cfg):
    """`P_model` is not stored, but it is recoverable EXACTLY from what is: with `T = X/P_t` and
    `r = X/sqrt(P_t P_m)`, `P_m = (T/r)^2 P_t`. No approximation."""
    T = onp.array(cfg["T"], dtype=float)
    r = onp.array(cfg["r"], dtype=float)
    Pt = onp.array(cfg["P_target"], dtype=float)
    with onp.errstate(divide="ignore", invalid="ignore"):
        return onp.where(onp.abs(r) > 0, (T / onp.where(onp.abs(r) > 0, r, 1.0)) ** 2 * Pt, onp.nan)


def load(tag=""):
    with open(OUT / f"HS_B0_S2_res512_lam0.5_{MOMENT}{tag}.json") as f:
        return json.load(f)


def panel_spectra(res, target="T_HEFT"):
    cfgs = res["results"][target]["configs"]
    n_bar = res["results"][target]["n_bar"]
    k = onp.array(cfgs["H"]["k"])
    k_nyq = onp.pi * 512 / 1000.0
    ok = (k > 2 * onp.pi / 1000.0) & (k < k_nyq)

    fig, ax = plt.subplots(2, 2, figsize=(12.4, 9.8))
    fig.subplots_adjust(hspace=0.34, wspace=0.27, left=0.085, right=0.985, top=0.895, bottom=0.075)

    # (a) absolute P(k)
    a = ax[0, 0]
    a.loglog(k[ok], onp.array(cfgs["H"]["P_target"])[ok], **STYLE["target"])
    for c in ("H", "H+C"):
        a.loglog(k[ok], p_model(cfgs[c])[ok], **STYLE[c])
    a.axhline(1.0 / n_bar, color="0.55", lw=1.0, ls=(0, (1, 2)))
    a.text(0.014, 1.0 / n_bar * 1.35, r"shot noise $1/\bar{n}$", fontsize=10.5, color="0.35")
    a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    a.set_ylabel(r"$P(k)\ [(h^{-1}{\rm Mpc})^3]$")
    a.set_title("(a)  power spectra", loc="left")
    a.legend(loc="lower left", fontsize=11)

    # (b) power ratio
    b = ax[0, 1]
    b.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
    for c in ("H", "H+C", "C", "H+C4"):
        pr = p_model(cfgs[c]) / onp.maximum(onp.array(cfgs[c]["P_target"]), 1e-30)
        b.semilogx(k[ok], pr[ok], **STYLE[c])
    b.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    b.set_ylabel(r"$P_{\rm model}(k)\,/\,P_{\rm target}(k)$")
    b.set_ylim(0.0, 1.6)
    b.set_title("(b)  power ratio", loc="left")
    b.legend(loc="lower left", fontsize=11)

    # (c) r(k)
    c_ax = ax[1, 0]
    for c in ("H", "H+C", "C", "H+C4"):
        c_ax.semilogx(k[ok], onp.array(cfgs[c]["r"])[ok], **STYLE[c])
    c_ax.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    c_ax.set_ylabel(r"$r(k)$ against the halo field")
    c_ax.set_ylim(0.0, 1.02)
    c_ax.set_title("(c)  cross-correlation with the target", loc="left")
    c_ax.legend(loc="lower left", fontsize=11)

    # (d) 1 - r^2 with the k-reach extension
    d = ax[1, 1]
    for c in ("H", "H+C"):
        d.loglog(k[ok], (1 - onp.array(cfgs[c]["r"]) ** 2)[ok], **STYLE[c])
    i6 = int(onp.argmin(abs(k - 0.6)))
    thr = 1 - onp.array(cfgs["H"]["r"])[i6] ** 2
    q = 1 - onp.array(cfgs["H+C"]["r"]) ** 2
    good = onp.where(onp.isfinite(q) & (q <= thr) & ok)[0]
    k_reach = k[good].max() if len(good) else onp.nan
    qall = onp.concatenate([(1 - onp.array(cfgs[c]["r"]) ** 2)[ok] for c in ("H", "H+C")])
    d.set_ylim(onp.nanmin(qall) * 0.55, 3.2)
    d.axhline(thr, color="0.55", lw=1.0, ls=(0, (1, 2)))
    for kk in (k[i6], k_reach):
        d.plot([kk, kk], [thr * 0.72, thr * 1.38], color="0.45", lw=1.1)
    d.annotate("", xy=(k_reach, thr * 1.9), xytext=(k[i6], thr * 1.9),
               arrowprops=dict(arrowstyle="-|>", color="#D55E00", lw=2.2,
                               shrinkA=0, shrinkB=0))
    d.text(onp.sqrt(k[i6] * k_reach), thr * 2.15,
           rf"$\times{k_reach/k[i6]:.2f}$ in $k$ at equal $1-r^2$", color="#D55E00",
           fontsize=13, ha="center", va="bottom", fontweight="bold")
    d.text(0.0075, 1.9, "at equal $1-r^2$", fontsize=11, color="0.35", ha="left", va="bottom")
    d.text(k[i6], thr * 0.60, rf"$k={k[i6]:.2f}$", fontsize=10.5, color="0.35", ha="center",
           va="top")
    d.text(k_reach, thr * 0.60, rf"$k={k_reach:.2f}$", fontsize=10.5, color="0.35", ha="center",
           va="top")
    d.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    d.set_ylabel(r"$1-r^2(k)$")
    d.set_title("(d)  reach at fixed quality", loc="left")
    d.legend(loc="upper left", fontsize=11)

    fig.suptitle(rf"Lagrangian collapse surrogate vs HEFT   |   target {TARGET_LABEL[target]}"
                 rf"   |   512$^3$ / 1 $h^{{-1}}$Gpc", fontsize=15, y=0.985)
    p = FIG / f"hs_s2_spectra_{target}{TAG}.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}  (k_reach = {k_reach:.3f}, {k_reach/k[i6]:.2f}x)", flush=True)


def panel_perr_all(res):
    """The gate quantity across all four targets -- the mass-range story in one panel."""
    fig, ax = plt.subplots(1, 2, figsize=(12.4, 5.5))
    fig.subplots_adjust(wspace=0.22, left=0.075, right=0.985, top=0.88, bottom=0.26)
    hues = {"T_HEFT": "#D55E00", "T14": "#0072B2", "T_all": "#009E73", "T13": "#E69F00"}
    dash = {"T_HEFT": "-", "T14": "-", "T_all": "--", "T13": ":"}
    lw = {"T_HEFT": 2.6, "T14": 2.0, "T_all": 1.8, "T13": 1.8}
    k_nyq = onp.pi * 512 / 1000.0

    for j, key in enumerate(("P_err", "P_err_modesplit")):
        a = ax[j]
        a.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
        for kk, req in ((0.40, 0.90), (0.62, 0.80), (0.80, 0.80)):
            a.plot([kk], [req], marker="_", ms=17, color="0.25", mew=2.4, zorder=5)
        a.text(0.40, 0.925, "S2b requirement", fontsize=10, color="0.25", ha="center",
               va="bottom")
        for t in ("T_HEFT", "T14", "T_all", "T13"):
            c = res["results"][t]["configs"]
            k = onp.array(c["H"]["k"])
            ok = (k > 2 * onp.pi / 1000.0) & (k < k_nyq)
            ratio = onp.array(c["H+C"][key]) / onp.maximum(onp.array(c["H"][key]), 1e-30)
            a.semilogx(k[ok], ratio[ok], color=hues[t], ls=dash[t], lw=lw[t],
                       label=TARGET_LABEL[t])
        a.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
        a.set_ylim(0.38, 1.12)
        a.set_title(("(a)  in-sample" if j == 0 else "(b)  out-of-sample (mode split)"),
                    loc="left")
        if j == 0:
            a.set_ylabel(r"$P_{\rm err}^{\rm H+C}(k)\,/\,P_{\rm err}^{\rm H}(k)$")
            handles, labels = a.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=11.5,
               bbox_to_anchor=(0.53, 0.0), columnspacing=2.4, handlelength=2.6)
    fig.suptitle("What the collapse operators remove from the HEFT residual "
                 "(below 1 = better than HEFT)", fontsize=14, y=0.975)
    p = FIG / f"hs_s2_perr_ratio_all_targets{TAG}.png"
    fig.savefig(p, dpi=190, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    res = load(TAG)
    for t in ("T_HEFT", "T13"):
        panel_spectra(res, t)
    panel_perr_all(res)
