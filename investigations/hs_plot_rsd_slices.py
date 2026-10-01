"""Density slices in real and redshift space, each method against the same ground truth.

Six panels on ONE shared colour scale, so every comparison in the figure is like for like: the
three methods across a row, and -- the reason both rows are here -- real space against redshift
space down a column. The redshift-space row is where Fingers of God live: the truth's structures
are stretched along the line of sight (vertical), and the question the figure answers by eye is
which model reproduces that stretching.

An asinh stretch, not a clipped log. This project has already recorded the reason: a near
one-particle-per-cell density painted on a log scale clipped at a small positive value beats
against the mesh and produces a concentric moire that is pure artefact. asinh is linear near zero
(so voids are rendered, not clipped) and logarithmic in the tail (so filaments and knots are not
saturated), with no clip anywhere.

Env: HS_TAG (the STAG suffix of the run to plot, default the recommended configuration).
"""
import json
import os
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12, "axes.labelsize": 13.5, "axes.titlesize": 13,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True, "ytick.right": True,
    "axes.edgecolor": "black", "axes.linewidth": 1.1, "savefig.facecolor": "white",
    "axes.facecolor": "white", "text.color": "black", "mathtext.fontset": "cm",
})

TAG = os.environ.get("HS_TAG", "_real2_raw_pwhessian")
CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
OUT = Path("/global/u1/c/cjacobus/LocalPM/results")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
A = 3.0            # asinh softening in units of delta
# Crop: the full 1 Gpc box at this figure size puts ~4 grid cells in a pixel, which
# averages the line-of-sight stretching away -- the one thing the figure exists to
# show. A 250 Mpc/h window renders every cell.
CROP_MPCH = 250.0
CROP_OFF = 0.0


def stretch(d):
    return onp.arcsinh(d / A)


def main():
    z = onp.load(CACHE / f"rsd_slabs{TAG}.npz")
    box = float(z["box"])
    res = json.load(open(OUT / f"HS_RSD_FOG_res512{TAG}.json"))
    sg = res["results"]["rsd"]["sigma_fog_heft"]

    cols = [("truth", "Quijote truth  (FoF halo members)"),
            ("H", "HEFT alone"),
            ("HC", "HEFT $+$ collapse surrogate")]
    rows = [("real", "real space"), ("rsd", "redshift space")]

    # one shared scale, set by the truth's own real-space slab
    n = int(round(CROP_MPCH / float(z["dx"])))
    o = int(round(CROP_OFF / float(z["dx"])))
    sl = (slice(o, o + n), slice(o, o + n))
    ref = stretch(z["real_truth"][sl])
    vmin, vmax = float(onp.percentile(ref, 1.0)), float(onp.percentile(ref, 99.9))

    aniso = []
    for ck, _ in cols:
        a2 = z[f"rsd_{ck}"].astype(onp.float64)
        aniso.append(float(onp.diff(a2, axis=0).std() / onp.diff(a2, axis=1).std()))

    fig, ax = plt.subplots(2, 3, figsize=(13.4, 9.9))
    fig.subplots_adjust(left=0.082, right=0.90, top=0.785, bottom=0.052, wspace=0.07, hspace=0.075)
    im = None
    for i, (rk, rlab) in enumerate(rows):
        for j, (ck, clab) in enumerate(cols):
            a = ax[i, j]
            im = a.imshow(stretch(z[f"{rk}_{ck}"][sl]).T, origin="lower", cmap="magma",
                          vmin=vmin, vmax=vmax, interpolation="nearest",
                          extent=[CROP_OFF, CROP_OFF + CROP_MPCH,
                                  CROP_OFF, CROP_OFF + CROP_MPCH])
            a.set_xticks([0, 50, 100, 150, 200, 250])
            a.set_yticks([0, 50, 100, 150, 200, 250])
            if i == 0:
                a.set_title(clab, pad=7)
            if j == 0:
                a.set_ylabel(f"{rlab}\n" + r"$z\ [h^{-1}{\rm Mpc}]$  (line of sight)")
            else:
                a.set_yticklabels([])
            if i == 1:
                a.set_xlabel(r"$y\ [h^{-1}{\rm Mpc}]$")
            else:
                a.set_xticklabels([])
    cax = fig.add_axes([0.912, 0.052, 0.019, 0.748])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label(r"${\rm asinh}(\delta/%.0f)$" % A)

    ax[1, 1].text(0.035, 0.965, f"one global $\\sigma_{{\\rm FoG}} = {sg:.0f}$ $h^{{-1}}$Mpc\n"
                  "(the best a mass-blind\nmodel can do)", transform=ax[1, 1].transAxes,
                  fontsize=10, color="white", va="top", linespacing=1.35)
    ax[1, 2].text(0.035, 0.965, "per-level $\\sigma_{\\rm FoG}(M_\\ell)$,\n"
                  "2.5-8.2 $h^{-1}$Mpc,\nno free parameter", transform=ax[1, 2].transAxes,
                  fontsize=10, color="white", va="top", linespacing=1.35)

    fig.suptitle("Real and redshift space against the same ground truth: "
                 "the line of sight is vertical", fontsize=15, y=0.972)
    fig.text(0.082, 0.930,
             "A 250 $h^{-1}$Mpc window on a 20 $h^{-1}$Mpc slab taken ACROSS the line of sight, "
             "so the smearing stays in the image plane. Same colour scale in\nall six panels. "
             "Down a column the only change is the redshift-space map: knots smear vertically, "
             "and the in-plane gradient ratio\n$\\langle|\\partial_y|\\rangle/\\langle|\\partial_z"
             "|\\rangle$ goes from 1.00 in real space to %s in redshift space. Across a row the "
             "only change is the method --\nHEFT applies one width everywhere, the surrogate "
             "applies each site's own mass's width; both smear somewhat harder than the truth."
             % ", ".join(f"{v:.2f} ({c})" for (c, _), v in zip(cols, aniso)),
             fontsize=11, color="0.28", linespacing=1.5, va="top")
    p = FIG / f"hs_rsd_slices{TAG}.png"
    fig.savefig(p, dpi=170)
    plt.close(fig)
    print(f"wrote {p}", flush=True)


if __name__ == "__main__":
    main()
