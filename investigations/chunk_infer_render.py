"""Convergence animation for the chunked parallel MAP, in this project's standard figure style.

STYLE (the one settled on in `heft_smooth_ns_render2.py` and used for every convergence movie
since -- this is now the default here too):

  * 2x2 grid: density slices on top, summary statistics below.
  * The two top panels are placed by INCHES via `add_axes`, not by `subplots`, so their left and
    right edges are exactly co-linear with the bottom panels'. `tight_layout` will not do this
    once the top panels are square images and the bottom ones are plots.
  * `Delta T / T` rather than a raw `P(k)` ratio, on a symmetric +-50% scale.
  * log-k axis, a vertical marker at the band edge `k_max`, no colorbar.
  * PhysRevD-style: serif text, inward ticks on all four sides, minor ticks on.
  * Faded history traces so convergence is visible within a single frame.

Usage: python3 chunk_infer_render.py [fps]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / "chunk_infer_frames"
FPS = int(sys.argv[1]) if len(sys.argv) > 1 else 3

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10,
    "legend.frameon": False, "figure.dpi": 150,
})

# inch-based layout: two square image panels on top, two plot panels below, edges co-linear
FIG_W, FIG_H = 7.4, 7.25
L, R, Tp, B = 0.62, 0.18, 0.78, 0.55          # outer margins (Tp leaves room
                                              # for BOTH the figure title and the panel titles)
GAP_X, GAP_Y = 0.78, 0.62
PANEL_W = (FIG_W - L - R - GAP_X) / 2
IMG_H = PANEL_W                                # square images
PLOT_H = FIG_H - Tp - B - GAP_Y - IMG_H


def _ax(fig, x_in, y_in, w_in, h_in):
    return fig.add_axes([x_in / FIG_W, y_in / FIG_H, w_in / FIG_W, h_in / FIG_H])


def main():
    meta = json.load(open(OUT / "chunk_infer_parallel.json"))
    hist = meta["history"]
    truth = onp.load(FRAMES / "truth_slice.npy")
    vmax = 3.0 * float(onp.std(truth))
    nside = int(round(meta["n_chunk"] ** (1 / 3)))
    res = truth.shape[0]
    k_max = meta["k_max"]
    core_mpc = 1000 // nside

    outdir = FRAMES / "png"
    outdir.mkdir(exist_ok=True)
    paths = []
    for h in hist:
        it = h["it"]
        rec = onp.load(FRAMES / f"slice_{it:03d}.npy")
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        y_img = B + PLOT_H + GAP_Y
        axes_img = [_ax(fig, L, y_img, PANEL_W, IMG_H),
                    _ax(fig, L + PANEL_W + GAP_X, y_img, PANEL_W, IMG_H)]
        axes_plt = [_ax(fig, L, B, PANEL_W, PLOT_H),
                    _ax(fig, L + PANEL_W + GAP_X, B, PANEL_W, PLOT_H)]

        for a, img, ttl in ((axes_img[0], truth, r"truth $\delta_L$"),
                            (axes_img[1], rec, f"reconstruction, iteration {it}")):
            a.imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                     extent=[0, 1000, 0, 1000], interpolation="nearest", aspect="equal")
            a.set_title(ttl, fontsize=10, pad=4)
            a.set_xlabel(r"$x\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            if a is axes_img[0]:
                a.set_ylabel(r"$y\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            else:
                a.set_yticklabels([])
            for c in range(1, nside):                      # the chunk cores
                a.axhline(1000 * c / nside, color="k", lw=0.7, alpha=0.5)
                a.axvline(1000 * c / nside, color="k", lw=0.7, alpha=0.5)

        k = onp.array(h["k"])
        # Delta T / T: the transfer-function deviation, not the raw power ratio
        for hh in hist[:it]:
            axes_plt[0].plot(k, onp.sqrt(onp.maximum(hh["pratio"], 0)) - 1.0,
                             color="0.85", lw=0.7)
            axes_plt[1].plot(k, hh["r"], color="0.85", lw=0.7)
        axes_plt[0].plot(k, onp.sqrt(onp.maximum(h["pratio"], 0)) - 1.0, color="C3", lw=1.7)
        axes_plt[1].plot(k, h["r"], color="C0", lw=1.7)

        for a, lab, lo, hi in ((axes_plt[0], r"$\Delta T/T$", -0.5, 0.5),
                               (axes_plt[1], r"$r(k)$", -0.05, 1.03)):
            a.axhline(0.0 if lo < 0 else 1.0, color="0.55", lw=0.8, zorder=0)
            a.axvline(k_max, color="0.25", ls=":", lw=1.1)
            a.set_xscale("log")
            a.set_xlim(k.min() * 0.9, k.max() * 1.1)
            a.set_ylim(lo, hi)
            a.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$", labelpad=2)
            a.set_ylabel(lab, labelpad=2)
        axes_plt[1].axhline(1.0, color="0.55", lw=0.8, zorder=0)
        axes_plt[0].text(k_max, 0.44, r"  $k_{\max}$", fontsize=8, color="0.25", ha="left")

        # two lines: the configuration is fixed, the iteration state is not
        fig.text(0.5, 1 - 0.16 / FIG_H,
                 f"chunked MAP: {res}$^3$ over 1 Gpc$/h$, {meta['n_chunk']} cores of "
                 f"{core_mpc} Mpc$/h$ on {meta['ndev']} GPUs",
                 ha="center", va="top", fontsize=10.5)
        fig.text(0.5, 1 - 0.40 / FIG_H,
                 f"iteration {it}   |   $\\chi^2+$prior $= {h['loss']:.3e}$",
                 ha="center", va="top", fontsize=9.5, color="0.25")
        p = outdir / f"frame_{it:03d}.png"
        fig.savefig(p, dpi=150)
        plt.close(fig)
        paths.append(p)
        del rec

    print(f"wrote {len(paths)} frames to {outdir}")
    try:
        from PIL import Image
        ims = [Image.open(p).convert("P", palette=Image.ADAPTIVE) for p in paths]
        gif = OUT / "chunk_infer_convergence.gif"
        ims[0].save(gif, save_all=True, append_images=ims[1:],
                    duration=int(1000 / FPS), loop=0)
        print(f"wrote {gif}")
    except Exception as e:
        print(f"(no gif: {type(e).__name__}: {e})")
    rc = os.system(f"cd {outdir} && ffmpeg -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -c:v libx264 -pix_fmt yuv420p "
                   f"-vf 'pad=ceil(iw/2)*2:ceil(ih/2)*2' {OUT}/chunk_infer_convergence.mp4")
    print("wrote mp4" if rc == 0 else "(no mp4: ffmpeg unavailable)")


if __name__ == "__main__":
    main()
