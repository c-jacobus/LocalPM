"""2x2 density-slice renderer: REAL-space delta_g and REDSHIFT-space delta_g^s, truth vs MAP fit.

No summary statistics -- four panels of field, nothing else. Rows are the two spaces, columns are
truth and fit, and every panel edge is co-linear by construction (inch-based axes rectangles with
the panel height set equal to the column width, so `aspect` never resizes a box; see
`heft_smooth_ns_render2.py` for why a GridSpec cannot do this with `aspect="equal"` images).

Each ROW carries its own asinh colour scale, shared between its truth and fit. Across rows it is
deliberately NOT shared: the real-space field is more sharply peaked than the redshift-space one
because the line-of-sight dispersion kernel and the `v_par/aH` shift both smear structure along
`z`, so one common scale would under-serve whichever row it was not chosen for. The comparison
the figure exists to make is truth-vs-fit WITHIN a row, and that one is valid.

The slice plane is x-z, i.e. it CONTAINS the line of sight (vertical). That is not a cosmetic
choice: the transverse x-y plane -- which a first version of this figure used -- has the LOS
perpendicular to the page, so the coherent `v_par/aH` shift and the Fingers-of-God dispersion both
move mass into and out of the slice and leave the two rows looking nearly identical. Measured
amplitudes here: coherent shift rms 2.96 Mpc/h = 1.51 cells (p99 8.1 Mpc/h), FoG `sigma_x` median
2.61 Mpc/h = 1.33 cells rising to 11.7 Mpc/h = 6.0 cells in the densest regions -- so the
elongation is real and several pixels tall where it matters, and the lower row should show
structures stretched VERTICALLY relative to the upper one.
"""
import json
import sys
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
_FFMPEG = "/pscratch/sd/c/cjacobus/conda-envs/LagrangianCA/bin/ffmpeg"
if Path(_FFMPEG).exists():
    matplotlib.rcParams["animation.ffmpeg_path"] = _FFMPEG
import matplotlib.pyplot as plt
from matplotlib import animation
from matplotlib.colors import LinearSegmentedColormap

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else
           "/pscratch/sd/c/cjacobus/hyppm_runs/smooth_ns_movie_tslavedfull_rs")
TAG = sys.argv[2] if len(sys.argv) > 2 else ""
OUTDIR = Path(__file__).resolve().parent.parent / "results"

SEQ = LinearSegmentedColormap.from_list("hyppm_seq", [
    "#f7fafd", "#d7e6f7", "#a9c9ee", "#6ba3e0", "#2a78d6", "#1b529a", "#0e2f5c"])
S_ASINH = 1.0
DPI = 200

W = 10.0
M_L, M_R, GAP_X = 1.30, 0.18, 0.35
COL_W = (W - M_L - M_R - GAP_X) / 2.0
M_T, GAP_Y, M_B = 0.55, 0.22, 1.15
H = M_T + 2 * COL_W + GAP_Y + M_B

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Computer Modern Roman", "DejaVu Serif"],
    "mathtext.fontset": "cm",
    "axes.labelsize": 14, "axes.titlesize": 14, "legend.fontsize": 10.5,
    "xtick.labelsize": 12, "ytick.labelsize": 12,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def stretch(a):
    return onp.arcsinh(a / S_ASINH)


def main():
    meta = json.loads((SRC / "meta.json").read_text())
    M = meta["meta"]
    z = onp.load(SRC / "frames.npz")
    n = len(M)
    if "truth_los" not in z.files:
        raise SystemExit(f"{SRC} has no LOS-plane slices (`truth_los`/`h*`/`j*`). Re-run with "
                         f"the patched runner -- the transverse x-y plane cannot show RSD.")
    # x-z plane: LOS (z) VERTICAL. The transverse x-y slices (`f*`/`g*`) are also stored but are
    # the wrong view here -- with the LOS perpendicular to the page, the coherent v_par/aH shift
    # and the FoG dispersion both act into and out of the slice and are invisible.
    fit_s = [z[f"h{i}"] for i in range(n)]
    fit_r = [z[f"j{i}"] for i in range(n)]
    tr_s, tr_r = z["truth_los"], z["truth_real_los"]
    box = meta["boxsize"]
    svals = onp.asarray([m["s"] for m in M])
    kms = onp.asarray([m["k_max"] for m in M])

    rows = [("real space", r"$\delta_g$", tr_r, fit_r),
            ("redshift space", r"$\delta_g^{\,s}$", tr_s, fit_s)]

    fig = plt.figure(figsize=(W, H), dpi=DPI)
    x1, x2 = M_L / W, (M_L + COL_W + GAP_X) / W
    cw, ch = COL_W / W, COL_W / H
    y_row = [(M_B + COL_W + GAP_Y) / H, M_B / H]      # row 0 on top
    ext = [0, box, 0, box]
    ims = []
    for ri, (rname, sym, tr, ft) in enumerate(rows):
        lo, hi = stretch(tr).min(), stretch(tr).max()
        ax_t = fig.add_axes([x1, y_row[ri], cw, ch])
        ax_f = fig.add_axes([x2, y_row[ri], cw, ch])
        ax_t.imshow(stretch(tr).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo, vmax=hi,
                    interpolation="nearest", aspect="auto")
        im = ax_f.imshow(stretch(ft[0]).T, origin="lower", extent=ext, cmap=SEQ, vmin=lo,
                         vmax=hi, interpolation="nearest", aspect="auto")
        ims.append(im)
        for ax in (ax_t, ax_f):
            ax.tick_params(which="both", direction="in", top=True, right=True)
            ax.minorticks_off()
        ax_t.set_ylabel(r"$z_{\rm LOS} \quad [h^{-1}\,\mathrm{Mpc}]$")
        ax_f.tick_params(labelleft=False)
        # Label all four panels the SAME way -- in-panel, top-left -- rather than axes titles
        # on the top row and in-panel text on the bottom. Mixed conventions read as an error.
        for ax, lbl in ((ax_t, "truth"), (ax_f, "MAP fit")):
            ax.text(0.035, 0.962, lbl + "        " + sym, transform=ax.transAxes,
                    ha="left", va="top", fontsize=14.5)
        if ri == 0:
            for ax in (ax_t, ax_f):
                ax.tick_params(labelbottom=False)
        else:
            for ax in (ax_t, ax_f):
                ax.set_xlabel(r"$x \quad [h^{-1}\,\mathrm{Mpc}]$")
        fig.text(0.34 / W, y_row[ri] + ch / 2.0, rname, rotation=90, ha="center",
                 va="center", fontsize=15)

    sup = fig.suptitle("", fontsize=14.5, y=1.0 - 0.30 / H)
    cap = (f"$L$={box:.0f} $h^{{-1}}$Mpc, RES={meta['res']}, $z=0$, continuous-$N_s$ MAP.  "
           f"Slice plane contains the line of sight ($z$, vertical).\n"
           f"Native {meta['res']}$^2$ px, no smoothing; asinh stretch shared within a row, not "
           f"between rows.  Only $\\delta_g^{{\\,s}}$ enters the likelihood.")
    fig.text(0.5, 0.155 / H, cap, ha="center", color="0.25", fontsize=9.8, linespacing=1.7)

    def update(i):
        ims[0].set_data(stretch(fit_r[i]).T)
        ims[1].set_data(stretch(fit_s[i]).T)
        sup.set_text(f"Real space vs redshift space      $s$={svals[i]:.2f},  "
                     f"$k_{{\\rm max}}$={kms[i]:.3f},  iter {max(M[i]['it'], 0)}")
        return ims

    out = OUTDIR / f"heft_smooth_ns_spaces_res{meta['res']}_L{box:.0f}_z0{TAG}.mp4"
    animation.FuncAnimation(fig, update, frames=n, blit=False).save(
        str(out), writer="ffmpeg", fps=12, dpi=DPI)
    print(f"saved {out}  ({n} frames, {int(W*DPI)}x{int(H*DPI)} px)")
    update(n - 1)
    fig.savefig(str(out).replace(".mp4", "_final.png"), dpi=DPI)
    print("saved final-frame PNG")


if __name__ == "__main__":
    main()
