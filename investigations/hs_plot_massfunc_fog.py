"""Two of the three comparisons asked for: the halo mass function per method, and the Fingers-of-God
velocity dispersion per velocity source.

They are plotted together because they are the same statement about the same missing ingredient
seen twice. HEFT's basis has no mass label, so it can predict neither panel; the collapse
surrogate carries a mass per level, so it predicts both -- and both panels show HOW WELL, against
an external reference that neither model can bias (the true FoF catalogue on the left, Evrard's
virial scaling on the right).

Colour is fixed per series, never cycled, from the CVD-validated Okabe-Ito subset used throughout
this series, each with its own dash pattern so identity never rests on hue.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 14, "axes.titlesize": 13,
    "xtick.labelsize": 11.5, "ytick.labelsize": 11.5,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.2, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "legend.frameon": False,
    "mathtext.fontset": "cm",
})

OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
C_TRUTH, C_MODEL, C_PEAK, C_REF = "#000000", "#0072B2", "#D55E00", "#009E73"


def main():
    mf = json.load(open(OUT / "HS_MASSFUNC_res512.json"))["rows"]
    fg = json.load(open(OUT / "HS_FOG_DISPERSION_res512_real2.json"))["rows"]

    fig = plt.figure(figsize=(13.2, 6.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[2.15, 1.0], hspace=0.09, wspace=0.235,
                          left=0.072, right=0.985, top=0.755, bottom=0.095)
    a0, a1 = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[1, 0])
    b0, b1 = fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 1])

    # ---------------- mass function ----------------
    M = onp.array([r["M"] for r in mf])
    dlnM = onp.log(onp.array([r["bin_hi"] for r in mf]) / onp.array([r["bin_lo"] for r in mf]))
    n_f = onp.array([r["n_fof"] for r in mf]) / dlnM
    n_m = onp.array([r["n_model"] for r in mf]) / dlnM
    n_p = onp.array([r["n_peakw"] for r in mf]) / dlnM
    a0.loglog(M, n_f, color=C_TRUTH, lw=2.4, marker="o", ms=5.5, label="true FoF catalogue")
    a0.loglog(M, n_m, color=C_MODEL, lw=2.2, ls="--", marker="s", ms=5,
              label="collapse surrogate (SMT, untuned)")
    a0.loglog(M, n_p, color=C_PEAK, lw=2.0, ls=":", marker="^", ms=5,
              label="  ...  $\\times$ Hessian peak weight")
    a0.set_ylabel(r"$dn/d\ln M\ \ [(h^{-1}{\rm Mpc})^{-3}]$")
    a0.set_xticklabels([])
    a0.text(0.035, 0.085, "HEFT predicts no mass function at all:\nits five operators carry no "
            "mass label.", transform=a0.transAxes, fontsize=10.5, color="0.3", linespacing=1.4)
    a0.legend(loc="upper right", fontsize=10.5)
    a0.set_title("(a)  Halo mass function", loc="left", pad=6)

    a1.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
    a1.semilogx(M, n_m / n_f, color=C_MODEL, lw=2.2, ls="--", marker="s", ms=5)
    a1.semilogx(M, n_p / n_f, color=C_PEAK, lw=2.0, ls=":", marker="^", ms=5)
    a1.fill_between([M.min() * 0.8, M.max() * 1.2], 0.75, 1.25, color="0.88", zorder=0, lw=0)
    a1.text(4.3e13, 1.32, "S3.1 gate: within 25%", fontsize=9.5, color="0.35")
    off = json.load(open(OUT / "HS_MASSFUNC_OFFSET_res512.json"))
    a1.text(0.035, 0.95, f"a single mass relabel ($\\alpha={off['alpha']:.2f}$) does NOT fix it:\n"
            f"worst |ratio$-$1| {off['worst_before']:.2f} $\\to$ {off['worst_after']:.2f}, still "
            f"a tilt", transform=a1.transAxes, fontsize=9.5, color="0.25", va="top",
            linespacing=1.35)
    a1.set_xlim(M.min() * 0.8, M.max() * 1.2)
    a1.set_ylim(0.0, 3.8)
    a1.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    a1.set_ylabel("model / true")

    # ---------------- FoG dispersion ----------------
    Mf = onp.array([r["m_med"] for r in fg])
    ev = onp.array([r["evrard_kms"] for r in fg])
    qj = onp.array([r["sigma_Quijote (truth)"] for r in fg])
    pm = onp.array([r["sigma_PM (model)"] for r in fg])
    b0.loglog(Mf, ev, color=C_REF, lw=2.0, ls="-.", label="Evrard+08 virial scaling (external)")
    b0.loglog(Mf, qj, color=C_TRUTH, lw=2.4, marker="o", ms=5.5,
              label="Quijote real velocities (truth)")
    b0.loglog(Mf, pm, color=C_MODEL, lw=2.2, ls="--", marker="s", ms=5,
              label="PM forward model ($N_P{=}16$)")
    b0.set_ylabel(r"$\sigma_{v,\parallel}$  [km s$^{-1}$]")
    b0.set_xticklabels([])
    b0.legend(loc="upper left", fontsize=10.5)
    b0.set_title("(b)  Fingers-of-God: intra-halo LOS velocity dispersion", loc="left", pad=6)

    b1.axhline(1.0, color="0.55", lw=1.0, ls=(0, (1, 2)))
    b1.semilogx(Mf, qj / ev, color=C_TRUTH, lw=2.4, marker="o", ms=5.5)
    b1.semilogx(Mf, pm / ev, color=C_MODEL, lw=2.2, ls="--", marker="s", ms=5)
    b1.semilogx(Mf, pm / qj, color="#E69F00", lw=2.0, ls=(0, (1, 1.6)), marker="v", ms=5,
                label="PM / truth")
    b1.set_xlabel(r"$M\ [h^{-1}M_\odot]$")
    b1.set_ylabel("ratio")
    b1.set_ylim(0.0, 1.15)
    b1.text(3.5e13, 0.855, "truth / Evrard: flat at 0.75-0.81", fontsize=9.5, color="0.2")
    b1.text(0.38, 0.295, "PM / truth: 0.36 $\\to$ 0.68 -- the PM's missing FoG,\n"
            "MASS-DEPENDENT, so no single width fixes it",
            transform=b1.transAxes, fontsize=9.5, color="#8a4500", linespacing=1.35, va="top")

    fig.suptitle("What a mass label buys: the two predictions HEFT structurally cannot make",
                 fontsize=14.5, y=0.972)
    fig.text(0.072, 0.912,
             "(a) The surrogate's abundance comes from the first-crossing probability alone -- no "
             "fitted parameter, no halo finder, SMT untuned. It is not yet within the S3.1 gate:\n"
             "too few small haloes, too many large ones, and a single mass relabel does not "
             "remove the tilt -- the SHAPE is wrong (slope -1.35 against the truth's -1.68).\n"
             "(b) Quijote's own dispersion tracks an "
             "EXTERNAL virial scaling at a flat 0.75-0.81 over two decades, which validates the\n"
             "velocity conversion and the estimator; the PM then has only 36-68% of it, "
             "worst at low mass -- the gap a per-level FoG kernel exists to close.",
             fontsize=10.5, color="0.28", linespacing=1.5, va="top")
    p = FIG / "hs_massfunction_and_fog.png"
    fig.savefig(p, dpi=185)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
