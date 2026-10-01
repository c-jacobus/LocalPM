"""Convergence animation for the band-limited chunked MAP, in this project's standard style.

STYLE, unchanged from `chunk_infer_render.py` / `heft_smooth_ns_render2.py` (the house default):
2x2 grid with density slices on top and summary statistics below; the two top panels placed by
INCHES via `add_axes` so their left and right edges are exactly co-linear with the bottom panels'
(`tight_layout` will not do this once the top panels are square images); `Delta T / T` rather than
a raw `P(k)` ratio on a symmetric +-50% scale; log-`k` axis; no colorbar; PhysRevD serif text with
inward ticks on all four sides; faded history traces so convergence is visible within one frame.

WHAT IS NEW HERE, and it is the point of animating an anneal at all: the fitted band MOVES. The
region above the current `k_max` is shaded out and the `k_max` marker slides right as the rungs
advance, so "the model is only being asked about modes it can actually reproduce, and the ask
widens" is legible rather than inferred. This is the same device `LADDER_RESULTS.md` sec 9 used
for its schedule bar. The bottom-right panel plots the TRUE `r(k)` against the input field. `eta(k)` is
the gate statistic and is reported in the tables; `r(k)` is what an animation should show,
because with `r_W = 1.0000` across this band the two are numerically the same curve and `r` is
the one a reader can interpret without the bound.

Usage: python3 chunk_infer_anneal_render.py <tag> [fps] [dl|model]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "anneal"
FPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
# "dl"    -- truth vs reconstructed INITIAL field. Gaussian by construction, so it looks smooth
#            at any band; this is the parameter being inferred.
# "model" -- the noisy DATA vs the forward-evolved model at the current iterate. This is where
#            nonlinear structure lives (filaments, knots); the initial field never shows it.
FIELD = sys.argv[3] if len(sys.argv) > 3 else "dl"
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / f"chunk_infer_{TAG}_frames"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10,
    "legend.frameon": False, "figure.dpi": 150,
})

FIG_W, FIG_H = 7.4, 7.25
L, R, Tp, B = 0.62, 0.18, 0.78, 0.55
GAP_X, GAP_Y = 0.78, 0.62
PANEL_W = (FIG_W - L - R - GAP_X) / 2
IMG_H = PANEL_W
PLOT_H = FIG_H - Tp - B - GAP_Y - IMG_H


def _ax(fig, x_in, y_in, w_in, h_in):
    return fig.add_axes([x_in / FIG_W, y_in / FIG_H, w_in / FIG_W, h_in / FIG_H])


def main():
    meta = json.load(open(OUT / f"chunk_infer_{TAG}.json"))
    hist = meta["history"]
    if FIELD == "model":
        truth = onp.load(FRAMES / "data_slice.npy")
        left_label = r"data ($z=0$, noisy)"
        right_label = "forward model, iteration {it}"
    else:
        truth = onp.load(FRAMES / "truth_slice.npy")
        left_label = r"truth $\delta_L$"
        right_label = "reconstruction, iteration {it}"
    # the model/data field is a HEFT-weighted DENSITY with mean ~1, not a zero-mean contrast --
    # plotted on a symmetric scale about zero it saturates to a solid colour, so subtract the
    # data's own mean and set the scale from the residual spread
    OFF = float(onp.mean(truth)) if FIELD == "model" else 0.0
    truth = truth - OFF
    vmax = 3.0 * float(onp.std(truth))
    res = truth.shape[0]
    nside = 2
    k_final = meta["k_final"]
    annealed = len(meta["rungs"]) > 1

    outdir = FRAMES / f"png_{FIELD}"
    outdir.mkdir(exist_ok=True)
    paths = []
    for n, h in enumerate(hist):
        it = h["it"]
        fp = FRAMES / (f"model_{it:03d}.npy" if FIELD == "model" else f"slice_{it:03d}.npy")
        if not fp.exists():
            continue
        rec = onp.load(fp)
        k = onp.array(h["k"])
        k_max = h["k_max"]
        fig = plt.figure(figsize=(FIG_W, FIG_H))
        y_img = B + PLOT_H + GAP_Y
        axes_img = [_ax(fig, L, y_img, PANEL_W, IMG_H),
                    _ax(fig, L + PANEL_W + GAP_X, y_img, PANEL_W, IMG_H)]
        axes_plt = [_ax(fig, L, B, PANEL_W, PLOT_H),
                    _ax(fig, L + PANEL_W + GAP_X, B, PANEL_W, PLOT_H)]

        for a, img, ttl in ((axes_img[0], truth, left_label),
                            (axes_img[1], rec - OFF, right_label.format(it=it))):
            a.imshow(img.T, origin="lower", cmap="RdBu_r", vmin=-vmax, vmax=vmax,
                     extent=[0, 1000, 0, 1000], interpolation="nearest", aspect="equal")
            a.set_title(ttl, fontsize=10, pad=4)
            a.set_xlabel(r"$x\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            if a is axes_img[0]:
                a.set_ylabel(r"$y\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
            else:
                a.set_yticklabels([])
            for c in range(1, nside):
                a.axhline(1000 * c / nside, color="k", lw=0.7, alpha=0.5)
                a.axvline(1000 * c / nside, color="k", lw=0.7, alpha=0.5)

        for hh in hist[:n]:
            axes_plt[0].plot(onp.array(hh["k"]),
                             onp.sqrt(onp.maximum(hh["pratio"], 0)) - 1.0, color="0.85", lw=0.7)
            axes_plt[1].plot(onp.array(hh["k"]), hh["r"], color="0.85", lw=0.7)
        axes_plt[0].plot(k, onp.sqrt(onp.maximum(h["pratio"], 0)) - 1.0, color="C3", lw=1.7)
        axes_plt[1].plot(k, h["r"], color="C0", lw=1.7)

        for a, lab, lo, hi in ((axes_plt[0], r"$\Delta T/T$", -0.5, 0.5),
                               (axes_plt[1], r"$r(k)$", -0.05, 1.03)):
            a.axhline(0.0 if lo < 0 else 1.0, color="0.55", lw=0.8, zorder=0)
            a.set_xscale("log")
            a.set_xlim(k.min() * 0.9, k.max() * 1.1)
            a.set_ylim(lo, hi)
            # the FITTED band: everything to the right of k_max is not in the likelihood
            a.axvspan(k_max, k.max() * 1.1, color="0.90", zorder=-5, lw=0)
            a.axvline(k_max, color="0.25", ls=":", lw=1.1)
            if annealed and k_max < k_final * 0.999:
                a.axvline(k_final, color="0.55", ls="--", lw=0.9)
            a.set_xlabel(r"$k\;[h\,\mathrm{Mpc}^{-1}]$", labelpad=2)
            a.set_ylabel(lab, labelpad=2)
        axes_plt[1].axhline(1.0, color="0.55", lw=0.8, zorder=0)
        axes_plt[0].text(k_max, 0.44, r"  $k_{\max}$", fontsize=8, color="0.25", ha="left")

        fig.text(0.5, 1 - 0.16 / FIG_H,
                 f"chunked MAP, band-limited likelihood: {res}$^3$ over 1 Gpc$/h$, "
                 f"8 cores of 500 Mpc$/h$",
                 ha="center", va="top", fontsize=10.5)
        rung_txt = (f"rung $N_P={h['n_p']}$   |   $k_{{\\max}}={k_max:.3f}$   |   "
                    if annealed else f"$N_P={h['n_p']}$   |   $k_{{\\max}}={k_max:.3f}$   |   ")
        fig.text(0.5, 1 - 0.40 / FIG_H,
                 f"iteration {it}   |   {rung_txt}$-\\ln P = {h['loss']:.3e}$",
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
        gif = OUT / f"chunk_infer_{TAG}_{FIELD}.gif"
        ims[0].save(gif, save_all=True, append_images=ims[1:],
                    duration=int(1000 / FPS), loop=0)
        print(f"wrote {gif}")
    except Exception as e:
        print(f"(no gif: {type(e).__name__}: {e})")
    # this node's ffmpeg has no libx264; VP9/webm is what is actually available here
    rc = os.system(f"cd {outdir} && ffmpeg -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -c:v libvpx-vp9 -b:v 2M -pix_fmt yuv420p "
                   f"{OUT}/chunk_infer_{TAG}_{FIELD}.webm")
    print("wrote webm" if rc == 0 else "(no webm: ffmpeg/VP9 unavailable)")


if __name__ == "__main__":
    main()
