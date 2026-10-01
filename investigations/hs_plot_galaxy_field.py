"""The galaxy field: what an observation hands you, what is actually fitted, and what each basis
predicts -- plus what the collapse operators buy on the observable rather than on halos.

Top row, one shared colour scale and an asinh stretch (linear through zero so voids render,
logarithmic in the tail so knots do not saturate; a clipped log on a near-one-object-per-cell
field beats against the mesh, which this project has already been bitten by once):

  1. Zheng-HOD galaxies Poisson-sampled at n_bar = 3e-4 -- the observable.
  2. The EXPECTED galaxy field -- the same HOD without the sampling, and the target that is
     actually fitted. Push 1 measured why: 72% of `P_err` against the sampled field is the
     target's own sampling noise, common to every arm, which buries the difference between them.
  3. HEFT alone.  4. HEFT + the collapse surrogate.

Bottom row, the gate quantity on both targets: the surrogate's share of HEFT's residual power, and
the phase correlation each basis reaches. Both targets are shown because the gap between them is
the sampling noise, not a modelling choice.
"""
import json
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 13, "axes.titlesize": 12.5,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.1, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "legend.frameon": False,
    "mathtext.fontset": "cm",
})
TAG = "_real2_raw_pwhessian_sc"
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
A = 3.0
CROP = 250.0
C_H, C_HC, C_EXP, C_SMP = "#0072B2", "#D55E00", "#000000", "#7F7F7F"
K_NYQ = onp.pi * 512 / 1000.0
K_F = 2 * onp.pi / 1000.0


def stretch(d):
    return onp.arcsinh(d / A)


def main():
    z = onp.load(CACHE / f"hod_fit_slabs{TAG}.npz")
    res = json.load(open(OUT / f"HS_GALFIT{TAG}.json"))["results"]
    dx = float(z["dx"])
    n = int(round(CROP / dx))
    sl = (slice(0, n), slice(0, n))
    ref = stretch(z["gal_expected"][sl])
    vmin, vmax = float(onp.percentile(ref, 1.0)), float(onp.percentile(ref, 99.9))

    fig = plt.figure(figsize=(14.6, 9.6))
    gs = fig.add_gridspec(1, 4, left=0.052, right=0.905, top=0.800, bottom=0.425,
                          wspace=0.075)
    gs2 = fig.add_gridspec(1, 2, left=0.062, right=0.987, top=0.325, bottom=0.068, wspace=0.235)

    panels = [("gal_sampled", "HOD galaxies, Poisson-sampled\n" r"($\bar n=3\times10^{-4}$) -- the observable"),
              ("gal_expected", "Expected galaxy field\n(the target that is fitted)"),
              ("gal_H", "HEFT alone\n" r"(5 operators)"),
              ("gal_HC", "HEFT $+$ collapse surrogate\n" r"(5 $+$ 10 operators)")]
    im = None
    for j, (key, ttl) in enumerate(panels):
        a = fig.add_subplot(gs[j])
        im = a.imshow(stretch(z[key][sl]).T, origin="lower", cmap="magma", vmin=vmin, vmax=vmax,
                      interpolation="nearest", extent=[0, CROP, 0, CROP])
        a.set_xticks([0, 100, 200])
        a.set_yticks([0, 100, 200])
        a.set_title(ttl, pad=7, fontsize=11.5, linespacing=1.4)
        a.set_xlabel(r"$y\ [h^{-1}{\rm Mpc}]$")
        if j == 0:
            a.set_ylabel(r"$z\ [h^{-1}{\rm Mpc}]$")
        else:
            a.set_yticklabels([])
    cax = fig.add_axes([0.917, 0.425, 0.016, 0.375])
    fig.colorbar(im, cax=cax).set_label(r"${\rm asinh}(\delta_g/%.0f)$" % A)

    k = onp.array(res["H"]["k"])
    ok = (k > K_F) & (k < K_NYQ)

    b1 = fig.add_subplot(gs2[0])
    b1.axhline(1.0, color="0.5", lw=1.0, ls=(0, (1, 2)))
    for suf, col, ls, lw, lab in (("", C_EXP, "-", 2.5, "expected target, SC (the fit's own)"),
                                  ("_sampled", C_SMP, "--", 2.5, "sampled target, SC")):
        rr = (onp.array(res["H+C"][f"P_err{suf}"]) /
              onp.maximum(onp.array(res["H"][f"P_err{suf}"]), 1e-30))
        b1.semilogx(k[ok], rr[ok], color=col, ls=ls, lw=lw, label=lab)
    # the same fit under the retired SMT barrier -- the barrier question, asked on the observable
    rsmt = json.load(open(OUT / "HS_GALFIT_real2_raw_pwhessian.json"))["results"]
    rr = (onp.array(rsmt["H+C"]["P_err"]) / onp.maximum(onp.array(rsmt["H"]["P_err"]), 1e-30))
    b1.semilogx(k[ok], rr[ok], color=C_H, ls=(0, (5, 2)), lw=1.9,
                label="expected target, SMT (retired)")
    b1.set_xlim(K_F * 0.95, K_NYQ * 1.05)
    b1.set_ylim(0.35, 1.45)
    b1.axvspan(K_F, 0.01256, color="0.90", zorder=0, lw=0)
    b1.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    b1.set_ylabel(r"$P_{\rm err}^{\rm H+C}/P_{\rm err}^{\rm H}$")
    b1.set_title("(a)  What the collapse operators buy on galaxies", loc="left", pad=6)
    b1.legend(loc="upper right", fontsize=9.8)

    b2 = fig.add_subplot(gs2[1])
    for cfg, col, ls in (("H", C_H, "--"), ("H+C", C_HC, "-")):
        b2.semilogx(k[ok], onp.array(res[cfg]["r"])[ok], color=col, ls=ls, lw=2.5,
                    label=f"{cfg}, expected")
        b2.semilogx(k[ok], onp.array(res[cfg]["r_sampled"])[ok], color=col, ls=(0, (1, 1.7)),
                    lw=1.9, label=f"{cfg}, sampled")
    b2.set_xlim(K_F * 0.95, K_NYQ * 1.05)
    b2.set_ylim(0.62, 1.012)
    b2.axvspan(K_F, 0.01256, color="0.90", zorder=0, lw=0)
    b2.set_xlabel(r"$k\ [h\,{\rm Mpc}^{-1}]$")
    b2.set_ylabel(r"$r(k)$  vs the galaxy target")
    b2.set_title("(b)  Phase agreement", loc="left", pad=6)
    b2.legend(loc="lower left", fontsize=10.2, ncol=2, columnspacing=1.3)

    km = (k > 0.02) & (k < K_NYQ)
    mean_sc = float(onp.mean((onp.array(res["H+C"]["P_err"]) / onp.array(res["H"]["P_err"]))[km]))
    dbar = float(onp.mean((onp.array(res["H+C"]["P_err"]) / onp.array(res["H"]["P_err"]))[km])
                 - onp.mean((onp.array(rsmt["H+C"]["P_err"]) / onp.array(rsmt["H"]["P_err"]))[km]))
    b1.text(0.975, 0.04, f"mean over $k>0.02$:  {mean_sc:.3f} (SC),  {mean_sc-dbar:.3f} (SMT)",
            transform=b1.transAxes, ha="right", va="bottom", fontsize=10, color="0.2")

    fig.suptitle("The galaxy field, and what the collapse surrogate is worth on it",
                 fontsize=14.5, y=0.972)
    fig.text(0.052, 0.905,
             "A 250 $h^{-1}$Mpc window on a 20 $h^{-1}$Mpc slab, one colour scale across all four "
             "maps, spherical-collapse barrier throughout. Shaded $k$ in (a, b): the 6-8-mode "
             "bins.\nThe surrogate removes about 40% of HEFT's residual power against the "
             "field being modelled, and about 15% against the sampled one -- that gap is the "
             "target's own\nshot noise, which no model can predict. On the galaxy field the SC "
             "barrier is slightly BETTER than the retired SMT one at every $k$ -- the opposite "
             "sign from the halo targets.\nBoth fitted maps are smooth minimum-variance "
             "predictions of a point process, so read them against the EXPECTED field, not the "
             "sampled one.",
             fontsize=10.6, color="0.28", linespacing=1.5, va="top")
    p = FIG / f"hs_galaxy_field{TAG}.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print(f"wrote {p}")
    for kq in (0.1, 0.2, 0.4, 0.62, 0.8):
        i = int(onp.argmin(abs(k - kq)))
        print(f"  k={k[i]:.3f}  ratio_exp={res['H+C']['P_err'][i]/res['H']['P_err'][i]:.4f}  "
              f"ratio_smp={res['H+C']['P_err_sampled'][i]/res['H']['P_err_sampled'][i]:.4f}  "
              f"r_H={res['H']['r'][i]:.4f}  r_HC={res['H+C']['r'][i]:.4f}")


if __name__ == "__main__":
    main()
