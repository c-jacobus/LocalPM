"""Native-resolution ZOOM on the evolved field -- no interpolation, no smoothing, no resampling.

WHY A ZOOM AT ALL. The whole-box panels show a `512^2` slice inside a ~500-pixel axes, so
matplotlib RESAMPLES the array down to the axes size before drawing. Every cell-scale feature is
destroyed by that resampling before it ever reaches the screen -- not by the physics. This renderer
crops to a window and draws it at >=1 device pixel per cell with `interpolation="nearest"`, so what
is on screen is exactly what is in the array.

WHAT THE ZOOM THEN REVEALS, and it is not a rendering problem. The mock these runs used is
essentially LINEAR. `chunk_infer_parallel.py` rescales the cached Quijote unit-growth `delta_L`
(`std = 1.8879` at RES=512) to `std = 0.05` -- dividing the real universe by `37.8x` -- and every
chunked-MAP script in this project inherited that line. The resulting z=0 field has
`std(delta) = 0.058` and spans `delta in [-0.24, +0.31]`: no halos, no sharp filaments, because at
that amplitude there is nothing nonlinear to form. `CA_SIGMA_IC=0` runs at the true amplitude.

SCALING. A z=0 density is strongly non-Gaussian with a long positive tail, so a symmetric linear
scale centred on the mean wastes almost all of its range on the tail and flattens the web. This
uses `log10(delta + 1 + eps)` by default (`ZR_SCALE=log`), which is the standard choice for
displaying a cosmic-web slice; `ZR_SCALE=lin` gives the old symmetric stretch for comparison.

Usage: python3 chunk_infer_zoom_render.py <tag> [fps] [zoom_mpc] [dl|model]
"""
import json
import os
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

TAG = sys.argv[1] if len(sys.argv) > 1 else "nl512scan"
FPS = int(sys.argv[2]) if len(sys.argv) > 2 else 4
ZOOM_MPC = float(sys.argv[3]) if len(sys.argv) > 3 else 250.0
FIELD = sys.argv[4] if len(sys.argv) > 4 else "model"
BOX = 1000.0
SCALE = os.environ.get("ZR_SCALE", "log" if FIELD == "model" else "lin")
CX = float(os.environ.get("ZR_CX", 0.5))       # window centre, as a fraction of the box
CY = float(os.environ.get("ZR_CY", 0.5))
OUT = Path(os.environ.get("HYPPM_OUT", "../results"))
FRAMES = OUT / f"chunk_infer_{TAG}_frames"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["DejaVu Serif"], "mathtext.fontset": "dejavuserif",
    "axes.linewidth": 0.9, "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "xtick.minor.visible": True,
    "ytick.minor.visible": True, "font.size": 9, "axes.labelsize": 10, "legend.frameon": False,
})


def crop(a, n_cells, i0, j0):
    return a[i0:i0 + n_cells, j0:j0 + n_cells]


def stretch(a):
    """`log10(1 + delta)` for a density, plain identity for the (Gaussian) initial field."""
    if SCALE == "log":
        return onp.log10(onp.maximum(a, 1e-3))
    return a


def main():
    meta = json.load(open(OUT / f"chunk_infer_{TAG}.json"))
    hist = meta["history"]
    res = int(meta["res"])
    dx = BOX / res
    n_cells = max(int(round(ZOOM_MPC / dx)), 8)
    i0 = min(max(int(round(CX * res)) - n_cells // 2, 0), res - n_cells)
    j0 = min(max(int(round(CY * res)) - n_cells // 2, 0), res - n_cells)

    if FIELD == "model":
        ref = onp.load(FRAMES / "data_slice.npy")
        left_label = r"data ($z=0$, noisy)"
        right_fmt = "forward model, iteration {it}"
        pre = "model"
    else:
        ref = onp.load(FRAMES / "truth_slice.npy")
        left_label = r"truth $\delta_L$"
        right_fmt = "reconstruction, iteration {it}"
        pre = "slice"

    ref_c = stretch(crop(ref, n_cells, i0, j0))
    if SCALE == "log":
        vmin, vmax = onp.percentile(ref_c, [0.5, 99.5])
    else:
        v = 3.0 * float(onp.std(ref_c))
        m = float(onp.mean(ref_c))
        vmin, vmax = m - v, m + v

    # >=1 device pixel per cell, and no resampling: panel size in inches x dpi >= n_cells
    dpi = 160
    px_per_cell = max(int(onp.ceil(420 / n_cells)), 1)
    panel_px = n_cells * px_per_cell
    panel_in = panel_px / dpi
    L, R, Tp, B, GAP = 0.70, 0.16, 0.62, 0.52, 0.42
    FIG_W = L + R + GAP + 2 * panel_in
    FIG_H = Tp + B + panel_in
    ext = [i0 * dx, (i0 + n_cells) * dx, j0 * dx, (j0 + n_cells) * dx]

    outdir = FRAMES / f"png_zoom_{FIELD}"
    outdir.mkdir(exist_ok=True)
    paths = []
    for h in hist:
        it = h["it"]
        fp = FRAMES / f"{pre}_{it:03d}.npy"
        if not fp.exists():
            continue
        cur = stretch(crop(onp.load(fp), n_cells, i0, j0))
        fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=dpi)
        axes = [fig.add_axes([L / FIG_W, B / FIG_H, panel_in / FIG_W, panel_in / FIG_H]),
                fig.add_axes([(L + panel_in + GAP) / FIG_W, B / FIG_H,
                              panel_in / FIG_W, panel_in / FIG_H])]
        for a, img, ttl in ((axes[0], ref_c, left_label),
                            (axes[1], cur, right_fmt.format(it=it))):
            a.imshow(img.T, origin="lower", cmap="inferno" if SCALE == "log" else "RdBu_r",
                     vmin=vmin, vmax=vmax, extent=ext, interpolation="none", aspect="equal",
                     resample=False)
            a.set_title(ttl, fontsize=10, pad=4)
            a.set_xlabel(r"$x\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
        axes[0].set_ylabel(r"$y\;[h^{-1}\mathrm{Mpc}]$", labelpad=2)
        axes[1].set_yticklabels([])
        fig.text(0.5, 1 - 0.14 / FIG_H,
                 f"{ZOOM_MPC:.0f} Mpc$/h$ zoom, {n_cells}$^2$ cells at $dx={dx:.2f}$ "
                 f"Mpc$/h$ (1 cell $\\geq$ {px_per_cell} px, no interpolation)",
                 ha="center", va="top", fontsize=10)
        fig.text(0.5, 1 - 0.36 / FIG_H,
                 f"iteration {it}   |   $k_{{\\max}}={h['k_max']:.3f}$   |   "
                 + (r"$\log_{10}(1+\delta)$" if SCALE == "log" else r"linear"),
                 ha="center", va="top", fontsize=9, color="0.25")
        p = outdir / f"frame_{it:03d}.png"
        fig.savefig(p, dpi=dpi)
        plt.close(fig)
        paths.append(p)
        del cur

    print(f"wrote {len(paths)} frames ({n_cells}^2 cells, {px_per_cell} px/cell) to {outdir}")
    rc = os.system(f"cd {outdir} && ffmpeg -y -loglevel error -framerate {FPS} "
                   f"-i frame_%03d.png -c:v libvpx-vp9 -b:v 3M -pix_fmt yuv420p "
                   f"{OUT}/chunk_infer_{TAG}_zoom_{FIELD}.webm")
    print("wrote webm" if rc == 0 else "(no webm)")


if __name__ == "__main__":
    main()
