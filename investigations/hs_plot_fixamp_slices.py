"""Sec 54: the fitted INITIAL field, MAP vs fixed amplitudes, as slices.

One-cell-thick (x, z) slice through y = L/2 of the unit-growth initial overdensity, colorcet `bkr`,
for the truth, the MAP, the fixed-amplitude and the hybrid fits (truth seed 0 by default). Top row
unsmoothed -- where the MAP's missing small-scale power is plain -- bottom row smoothed at
4 h^-1 Mpc, the six-panel movie's default. One colour scale per row, set by the truth.

usage: python hs_plot_fixamp_slices.py [seed]
"""
import sys
from pathlib import Path

import numpy as np
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
import colorcet as cc

from hyppm.inference import heft_common as hc
from hyppm.inference.heft_prior import build_whitening_heft
from hs_plot_statplots_style import FIG

R = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
RES, BOX = 128, 250.0


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    suf = "" if seed == 0 else "_t1"
    which = sys.argv[2] if len(sys.argv) > 2 else "fixamp"
    if which == "slide":       # sec 55: the freeze scale sliding with the band, to k = 0.6
        cols = [("truth", None),
                ("MAP (free amplitudes)", f"hs_collapse_anneal_tslaved{suf}"),
                (r"frozen above $k=0.3$", f"hs_collapse_anneal_tslaved_freezek0.3{suf}"),
                (r"sliding to 0.6, held", f"hs_collapse_anneal_tslavedfull_freezeslide1_kf0.6{suf}"),
                (r"sliding to 0.6, resampled",
                 f"hs_collapse_anneal_tslavedfull_freezeslide1rs_kf0.6{suf}")]
    else:
        cols = [("truth", None),
                ("MAP (free amplitudes)", f"hs_collapse_anneal_tslaved{suf}"),
                ("fixed amplitudes", f"hs_collapse_anneal_tslaved_fixamp{suf}"),
                (r"hybrid (fixed above $k=0.3$)", f"hs_collapse_anneal_tslaved_fixampk0.3{suf}"),
                (r"frozen above $k=0.3$", f"hs_collapse_anneal_tslaved_freezek0.3{suf}")]
    s2x, x2s, _, draw = build_whitening_heft(RES, BOX, hc.QUIJOTE_COSMO_KWARGS)

    def field(x):
        return np.asarray(jnp.fft.irfftn(x2s(jnp.asarray(x)), s=(RES,) * 3))[:, RES // 2, :]

    sl = {}
    for lab, d in cols:
        if d is None:
            sl[lab] = field(s2x(draw(np.random.default_rng(seed))).at[0, 0, 0].set(0.0))
        elif (R / d / "frames.npz").exists():
            sl[lab] = field(np.load(R / d / "frames.npz")["x_final"])
    dx = BOX / RES
    rows = [("unsmoothed (one cell)", 0.0), (r"smoothed, $4\,h^{-1}$Mpc", 4.0)]
    fig, ax = plt.subplots(2, len(sl), figsize=(3.1 * len(sl) + 0.9, 6.9),
                           gridspec_kw=dict(wspace=0.04, hspace=0.10))
    for i, (rlab, sm) in enumerate(rows):
        im_row = {k: (gaussian_filter(v, sm / dx, mode="wrap") if sm else v) for k, v in sl.items()}
        lim = float(np.percentile(np.abs(im_row["truth"]), 99.5))
        for j, (lab, img) in enumerate(im_row.items()):
            a = ax[i, j]
            im = a.imshow(img.T, origin="lower", cmap=cc.cm.bkr, vmin=-lim, vmax=lim,
                          extent=[0, BOX, 0, BOX], interpolation="nearest")
            a.set_xticks([0, 100, 200])
            a.set_yticks([0, 100, 200])
            a.tick_params(direction="in", top=True, right=True, labelsize=10)
            if i == 0:
                a.set_title(lab, fontsize=12)
            if j == 0:
                a.set_ylabel(rlab + "\n" + r"$z\ [h^{-1}\mathrm{Mpc}]$", fontsize=11)
            else:
                a.set_yticklabels([])
            if i == 1:
                a.set_xlabel(r"$x\ [h^{-1}\mathrm{Mpc}]$", fontsize=11)
            else:
                a.set_xticklabels([])
            a.text(0.03, 0.97, f"rms {img.std():.2f}", transform=a.transAxes, ha="left",
                   va="top", fontsize=9, color="w",
                   bbox=dict(facecolor="k", alpha=0.45, lw=0, pad=1.5))
        cb = fig.colorbar(im, ax=ax[i, :].tolist(), fraction=0.02, pad=0.01)
        cb.set_label(r"$\delta_L$ (unit growth)", fontsize=11)
    fig.suptitle(f"collapse-only anneal, initial field after 200 iterations (truth seed {seed})",
                 fontsize=13, y=0.97)
    out = FIG / (f"hs_slide_ic_slices_seed{seed}" if which == "slide" else f"hs_fixamp_ic_slices_seed{seed}")
    fig.savefig(f"{out}.png", dpi=150, bbox_inches="tight")
    fig.savefig(f"{out}.pdf", bbox_inches="tight")
    print(f"wrote {out}.png")


if __name__ == "__main__":
    main()
