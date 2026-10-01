"""HOD and spectra figures in the KALEIDO `Stat_Plots` house style.

The figure grammar is lifted from `~/KALEIDO/Stat_Plots.ipynb` so these sit beside that
notebook's own panels without looking foreign: serif/Computer-Modern text, inward ticks on all four
sides, `cmocean.phase` colours taken at `linspace(0.1, 0.9, 5)`, `lw = 2`, a thin grey reference
line, log `k` from `10^-2` to Nyquist, frameless legends split into a LINE-STYLE legend and a
COLOUR-square legend, and the two-panel layout of its combined-spectrum figure with the right
panel's axis on the right. The baseline in every panel is drawn the way that notebook draws its
Zel'dovich baseline -- grey and dashed -- so "ours" versus "the thing it replaces" reads the same.

Four figures:
  1. hs_hod_penalty_prd      -- the HOD constraint: model error free vs HOD-constrained, and the
                                penalty, for production collapse-only, its argmax diagnostic, H+C
  2. hs_galaxy_spectra_prd   -- galaxy field, real space, EXPECTED target: dP/P and r^2 for
                                H, C0, C1, H+C
  3. hs_galaxy_r2_rsd_prd    -- r^2 in real and redshift space against the sampled catalogue,
                                H / C / H+C, both realisations (stacked, as its velocity figure)
  4. hs_barrier_spectra_prd  -- halos: SMT vs SC barrier, dP/P and r^2, both realisations

The `k < 10^-2` bins hold 6-12 modes; the house x-range starts at `10^-2`, which excludes them.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

try:
    import cmocean
    cmap_ph = cmocean.cm.phase
except ImportError:
    cmap_ph = plt.get_cmap("twilight")

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14,
    "axes.titlesize": 14,
    "legend.fontsize": 11,
    "xtick.labelsize": 12,
    "ytick.labelsize": 12,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.linewidth": 1.2,
})

OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
COL = cmap_ph(np.linspace(0.1, 0.9, 5))
K_NYQ = np.pi * 512 / 1000.0
KLO, KHI = 1e-2, K_NYQ
XLAB = r"$k \quad [h\,\mathrm{Mpc}^{-1}]$"
REF = dict(color="0.7", lw=1.2, zorder=0)
BASE = dict(color="0.55", ls="--", lw=1.8, alpha=0.9)
NBAR_INV = 3335.0           # 1/n_bar of the HOD sample, sec 37.1


def kok(k, n_modes=None, n_min=50):
    """House k-range; bins with fewer than `n_min` modes are dropped -- the geometric binning puts
    only 8 modes in the first bin above 1e-2, and that single bin is a sample-variance spike."""
    k = np.asarray(k)
    ok = (k >= KLO) & (k <= KHI)
    if n_modes is not None:
        ok &= np.asarray(n_modes) >= n_min
    return ok


def style_k(a):
    a.set_xscale("log")
    a.set_xlim(KLO, KHI)
    a.set_xlabel(XLAB)
    a.tick_params(which="both", direction="in", top=True, right=True)


def right_axis(a):
    a.yaxis.set_label_position("right")
    a.yaxis.tick_right()
    a.tick_params(which="both", left=True, labelleft=False)


def colour_legend(a, items, loc):
    return a.legend(handles=[Line2D([0], [0], color=c, marker="s", ls="None", markersize=7,
                                    label=l) for c, l in items],
                    frameon=False, loc=loc, handletextpad=0.6)


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(FIG / f"{name}.{ext}", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"wrote {FIG / (name + '.png')}")


# ------------------------------------------------------------------------------------------ 1
def fig_hod():
    g = json.load(open(OUT / "HS_GALFIT_real2_raw_pwhessian_sc.json"))["results"]["H+C"]
    kn = np.array(g["k"])
    noise = np.array(g["P_err_sampled"]) - np.array(g["P_err"])   # target sampling noise, per k
    # the noise is itself estimated per bin; below ~200 modes the estimate is too noisy to subtract
    enough = np.array(g["n_modes"]) >= 200
    arms = [("C0, production", "HS_H1_HOD_REFIT_real2_C.json", COL[3]),
            ("C0, argmax labels", "HS_H1_HOD_REFIT_real2_C_argmax.json", COL[4]),
            ("H$+$C", "HS_H1_HOD_REFIT_real2_HC.json", COL[1])]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    fig.subplots_adjust(wspace=0.04)
    for lab, f, c in arms:
        d = json.load(open(OUT / f))
        k = np.array(d["k"])
        assert np.allclose(k, kn), "noise curve and fit must share k bins"
        mF = np.array(d["P_err_F"]) - noise
        mA = np.array(d["arms"]["HOD+A"]["P_err"]) - noise
        ok = kok(k) & enough & (mF > 0.05 * noise)
        ax[0].semilogx(k[ok], 100 * mF[ok] / NBAR_INV, color=c, lw=2.0, ls="-")
        ax[0].semilogx(k[ok], 100 * mA[ok] / NBAR_INV, color=c, lw=2.0, ls="--", alpha=0.85)
        ax[1].semilogx(k[ok], mA[ok] / mF[ok], color=c, lw=2.0)
    ax[1].axhline(1.0, **REF)
    for a in ax:
        style_k(a)
    ax[0].set_ylabel(r"model error $\;P^{\rm model}_{\rm err}(k)\,\bar n \quad [\%]$")
    ax[0].set_ylim(0, 62)
    ax[1].set_ylabel(r"$P^{\rm model}_{\rm err,\,HOD}(k)\,/\,P^{\rm model}_{\rm err,\,free}(k)$")
    ax[1].set_ylim(0.85, 2.7)
    right_axis(ax[1])
    ax[0].legend(handles=[Line2D([0], [0], color="k", lw=2.0, ls="-", label="free coefficients"),
                          Line2D([0], [0], color="0.4", lw=2.0, ls="--", label="HOD-constrained")],
                 frameon=False, loc="lower left")
    colour_legend(ax[1], [(c, l) for l, _, c in arms], "upper right")
    save(fig, "hs_hod_penalty_prd")


# ------------------------------------------------------------------------------------------ 2
def fig_galaxy_spectra():
    n = json.load(open(OUT / "HS_GALFIT_real2_raw_pwhessian_sc_nested.json"))["results"]
    arms = [("H", "HEFT", None), ("C0", "Collapse", COL[3]), ("C1", r"Collapse $+\,O_1$", COL[4]),
            ("H+C", r"HEFT $+$ Collapse", COL[1])]
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    fig.subplots_adjust(wspace=0.04)
    for key, lab, c in arms:
        d = n[key]
        k = np.array(d["k"])
        T, r = np.array(d["T"]), np.array(d["r"])
        ok = kok(k, d["n_modes"]) & np.isfinite(T) & np.isfinite(r) & (r > 0)
        dP = 100 * ((T / r) ** 2 - 1)            # P_model/P_target - 1, exact from T and r
        kw = BASE if c is None else dict(color=c, lw=2.4 if key == "C0" else 2.0, ls="-")
        ax[0].semilogx(k[ok], dP[ok], **kw)
        ax[1].semilogx(k[ok], (r ** 2)[ok], **kw)
    ax[0].axhline(0.0, **REF)
    ax[1].axhline(1.0, **REF)
    for a in ax:
        style_k(a)
    ax[0].set_ylabel(r"$\Delta P(k)\,/\,P_{\rm galaxy}(k) \quad [\%]$")
    ax[0].set_ylim(-45, 8)
    ax[1].set_ylabel(r"$r^2(k) \equiv P_\times^2(k)\,/\,[P_{\rm galaxy}(k)\,P_{\rm Model}(k)]$")
    ax[1].set_ylim(0.75, 1.01)
    right_axis(ax[1])
    ax[0].legend(handles=[Line2D([0], [0], color=COL[3], lw=2.4, label="Collapse (ours)"),
                          Line2D([0], [0], **BASE, label="HEFT")],
                 frameon=False, loc="lower left")
    colour_legend(ax[1], [(c, l) for _, l, c in arms if c is not None], "lower left")
    save(fig, "hs_galaxy_spectra_prd")


# ------------------------------------------------------------------------------------------ 3
def fig_galaxy_r2_rsd():
    arms = [("H", "HEFT", None), ("C", "Collapse", COL[3]), ("HC", r"HEFT $+$ Collapse", COL[1])]
    fig, ax = plt.subplots(2, 1, figsize=(5.2, 6.0), dpi=300, sharex=True)
    fig.subplots_adjust(hspace=0.12)
    for seed, lw, al in ((2, 2.0, 1.0), (1, 1.1, 0.55)):
        R = json.load(open(OUT / f"HS_GALRSD_real{seed}_raw_pwhessian_sc_gfsat.json"))["results"]
        for j, sp in enumerate(("real", "rsd")):
            for key, lab, c in arms:
                d = R[sp][key]
                k, r = np.array(d["k"]), np.array(d["r"])
                ok = kok(k, d["n_modes"]) & np.isfinite(r)
                kw = (dict(BASE, lw=lw * 0.9, alpha=al * 0.9) if c is None
                      else dict(color=c, lw=lw, ls="-", alpha=al))
                ax[j].semilogx(k[ok], (r ** 2)[ok], **kw)
    for j, sp in enumerate(("real space", "redshift space")):
        ax[j].axhline(1.0, **REF)
        ax[j].set_xscale("log")
        ax[j].set_xlim(KLO, KHI)
        ax[j].set_ylim(0.42 if j else 0.6, 1.01)
        ax[j].set_ylabel(r"$r^2(k)$,  " + sp)
        ax[j].tick_params(which="both", direction="in", top=True, right=True)
    ax[1].set_xlabel(XLAB)
    colour_legend(ax[0], [(c if c is not None else "0.55", l) for _, l, c in arms], "lower left")
    ax[1].legend(handles=[Line2D([0], [0], color="k", lw=2.0, label="seed 2"),
                          Line2D([0], [0], color="k", lw=1.1, alpha=0.55, label="seed 1")],
                 frameon=False, loc="lower left")
    save(fig, "hs_galaxy_r2_rsd_prd")


# ------------------------------------------------------------------------------------------ 4
def fig_barrier_spectra():
    fig, ax = plt.subplots(1, 2, figsize=(9.2, 4.0), dpi=300)
    fig.subplots_adjust(wspace=0.04)
    for suf, c in (("", None), ("_sc", COL[3])):
        for seed, lw, al in ((2, 2.0, 1.0), (1, 1.1, 0.55)):
            d = json.load(open(OUT / f"HS_B0_S2_res512_lam0.5_exact_real{seed}_raw_pwhessian{suf}"
                               f".json"))["results"]["T_HEFT"]["configs"]["H+C"]
            k, T, r = np.array(d["k"]), np.array(d["T"]), np.array(d["r"])
            ok = kok(k, d["n_modes"]) & np.isfinite(T) & np.isfinite(r) & (r > 0)
            kw = (dict(BASE, lw=lw * 0.9, alpha=al * 0.9) if c is None
                  else dict(color=c, lw=lw, ls="-", alpha=al))
            ax[0].semilogx(k[ok], 100 * ((T / r) ** 2 - 1)[ok], **kw)
            ax[1].semilogx(k[ok], (r ** 2)[ok], **kw)
    ax[0].axhline(0.0, **REF)
    ax[1].axhline(1.0, **REF)
    for a in ax:
        style_k(a)
    ax[0].set_ylabel(r"$\Delta P(k)\,/\,P_{\rm halo}(k) \quad [\%]$")
    ax[0].set_ylim(-50, 5)
    ax[1].set_ylabel(r"$r^2(k) \equiv P_\times^2(k)\,/\,[P_{\rm halo}(k)\,P_{\rm Model}(k)]$")
    ax[1].set_ylim(0.55, 1.01)
    right_axis(ax[1])
    ax[0].legend(handles=[Line2D([0], [0], color=COL[3], lw=2.0, label=r"SC barrier $B=\delta_c$"),
                          Line2D([0], [0], **BASE, label="SMT barrier (retired)")],
                 frameon=False, loc="lower left")
    ax[1].legend(handles=[Line2D([0], [0], color="k", lw=2.0, label="seed 2"),
                          Line2D([0], [0], color="k", lw=1.1, alpha=0.55, label="seed 1")],
                 frameon=False, loc="lower left")
    save(fig, "hs_barrier_spectra_prd")


if __name__ == "__main__":
    fig_hod()
    fig_galaxy_spectra()
    fig_galaxy_r2_rsd()
    fig_barrier_spectra()
