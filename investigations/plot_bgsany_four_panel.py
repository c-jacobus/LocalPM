"""Four panels from a real-data lightcone MAP's movie frames (lightcone_map_sharded.py with LH_DATA): the equatorial
slab through the observer -- the MAP realisation's initial conditions delta_L, its evolved matter rho_m / rhobar_m on
the lightcone, the predicted redshift-space galaxy density delta_g and the observed one (DESI). Display conventions are
the six-panel movie's (anneal_six_panel_format.ipynb): cmocean:balance for delta_L (2 Mpc/h smoothing, in units of its
std, +-3), balance_red reversed with asinh(rho/rhobar) over 0-10 for the matter, balance_blue with asinh(delta_g) over
-1..3 for both galaxy panels at the native cell (no smoothing: FoG visible). delta_g = field / gbar(r) - 1 with gbar(r)
the model's azimuthal mean (the normalisation data and model share). The footprint is outlined on every panel and
greyed on the data panel only (the model is a full-volume realisation; outside the footprint it is free structure).
The observer is marked with the Earth symbol (a white open circle with a vertical and a horizontal line).

    python plot_bgsany_four_panel.py TAG FOOTPRINT_MASK.npy [FRAME]       -> results/four_panel_<TAG>.png
    FP_LABEL="DESI DR1 BGS_ANY" names the data panel.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
from scipy.ndimage import gaussian_filter
from cmap import Colormap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyppm.balance_cmaps import balance_blue, balance_red  # noqa: E402

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.0, "font.size": 11})


def earth_symbol(ax, x, y, size=15, color="white"):
    """the Earth symbol as a text glyph: U+2295 (circled plus). U+1F728 (the alchemical Earth glyph) is in no font
    installed here (fc-list ':charset=1f728' is empty); U+2295 is the astronomical symbol and renders from DejaVu Sans.
    A 0.8 px dark stroke keeps it visible on light pixels without the heavy halo of marker overlays."""
    ax.text(x, y, "\u2295", color=color, fontsize=size, ha="center", va="center", fontfamily="DejaVu Sans",
            path_effects=[pe.Stroke(linewidth=0.8, foreground="black"), pe.Normal()], zorder=10)


def main(tag, mask_path, frame=-1):
    run = RUNS / f"ms_msl_movie_{tag}"
    z = np.load(run / "frames.npz")
    meta = json.load(open(run / "meta.json"))
    n = len(meta["meta"])
    i = frame % n
    it = meta["meta"][i]["it"]
    ic, dm = z[f"six_ic{i}"].astype(np.float64), z[f"six_dm{i}"].astype(np.float64)
    gal, data = z[f"six_gsm{i}"].astype(np.float64), z[f"six_dsm{i}"].astype(np.float64)
    LX, LY = meta.get("extent", [meta["boxsize"]] * 2)
    m = np.load(mask_path) > 0.5
    assert m.shape == data.shape, (m.shape, data.shape)
    f = data.shape[0] // ic.shape[0]                       # the IC / matter slabs are coarser (f x f pixels)
    m_c = m.reshape(ic.shape[0], f, ic.shape[1], f).mean((1, 3)) > 0.5

    # galaxies: delta_g = field / gbar(r) - 1, gbar(r) the model's azimuthal mean in 10 Mpc/h rings (as plot_desi_vs_model)
    px = LX / data.shape[0]
    xc = (np.arange(data.shape[0]) + 0.5) * px - 0.5 * LX
    yc = (np.arange(data.shape[1]) + 0.5) * px - 0.5 * LY
    R = np.hypot(xc[:, None], yc[None, :])
    rb = np.minimum((R / 10.0).astype(int), 400)
    gbar = (np.bincount(rb.ravel(), gal.ravel(), 401) / np.maximum(np.bincount(rb.ravel(), None, 401), 1))[rb]
    dg_model, dg_data = gal / gbar - 1.0, np.where(m, data / gbar - 1.0, np.nan)
    ok = m & np.isfinite(dg_data)
    r_pix = float(np.corrcoef(dg_data[ok], dg_model[ok])[0, 1])

    # initial conditions: 2 Mpc/h smoothing, in units of the slab's own std, +-3 (IC_SMOOTH_MPC, IC_NORM, IC_LIM)
    px_c = LX / ic.shape[0]
    ic_s = gaussian_filter(ic, 2.0 / px_c, mode="wrap")
    ic_s = ic_s / ic_s.std()
    # matter: asinh(rho / rhobar) over 0..10 (DM_SOFT, DM_RANGE)
    dm_s = np.arcsinh(dm)
    dm_lo, dm_hi = np.arcsinh(0.0), np.arcsinh(10.0)
    # galaxies: asinh(delta_g) over -1..3 (GAL_SOFT; the side-by-side's limits), native cell
    g_lo, g_hi = np.arcsinh(-1.0), np.arcsinh(3.0)

    cm_ic = Colormap("cmocean:balance").to_mpl()
    cm_dm = balance_red().reversed().to_mpl()
    cm_g = balance_blue().to_mpl().copy(); cm_g.set_bad("0.82")
    label = os.environ.get("FP_LABEL", "DESI DR1 BGS_ANY")
    panels = [
        (ic_s, cm_ic, -3.0, 3.0, rf"initial conditions $\delta_L$ (MAP realisation, iteration {it})", m_c, "0.25"),
        (dm_s, cm_dm, dm_lo, dm_hi, r"evolved matter $\rho_m / \hat{\rho}_m$ (MAP, on the lightcone)", m_c, "white"),
        (np.arcsinh(dg_model), cm_g, g_lo, g_hi, r"predicted $\delta_g$ (HEFT + FoG, redshift space)", m, "white"),
        (np.arcsinh(dg_data), cm_g, g_lo, g_hi, rf"observed $\delta_g$ ({label})", m, "white"),
    ]
    fig, axs = plt.subplots(2, 2, figsize=(13.0, 14.6), sharex=True, sharey=True, constrained_layout=True)
    ims = []
    for ax, (a, cm, lo, hi, title, mk, cc) in zip(axs.flat, panels):
        im = ax.imshow(a.T, origin="lower", extent=[0, LX, 0, LY], cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ims.append(im)
        pxm = LX / mk.shape[0]
        ax.contour((np.arange(mk.shape[0]) + 0.5) * pxm, (np.arange(mk.shape[1]) + 0.5) * pxm, mk.T.astype(float),
                   levels=[0.5], colors=cc, linewidths=0.6)
        earth_symbol(ax, 0.5 * LX, 0.5 * LY)
        ax.set_title(title, fontsize=12.5)
        ax.set_aspect("equal")
    for ax in axs[1]:
        ax.set_xlabel(r"$x\quad[h^{-1}\,\mathrm{Mpc}]$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$y\quad[h^{-1}\,\mathrm{Mpc}]$")
    # colorbars: one each for the IC and matter panels, one shared by the two galaxy panels
    cb = fig.colorbar(ims[0], ax=axs[0, 0], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3]); cb.set_label(r"$\delta_L / \sigma$ (2 $h^{-1}$Mpc smoothing)")
    cb = fig.colorbar(ims[1], ax=axs[0, 1], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
    tv = [0, 1, 3, 10]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
    cb.set_label(r"$\rho_m / \hat{\rho}_m$")
    cb = fig.colorbar(ims[3], ax=list(axs[1]), orientation="horizontal", fraction=0.03, pad=0.03, aspect=70)
    tv = [-1, 0, 1, 3]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
    cb.set_label(r"$\delta_g$ (native 1.95 $h^{-1}$Mpc cell, no smoothing)")
    fig.suptitle(f"{tag}: equatorial slab through the observer ($\\oplus$), footprint outlined; "
                 rf"pixel correlation of the galaxy panels inside the footprint $r = {r_pix:.2f}$", fontsize=12)
    Rc = np.hypot(((np.arange(ic.shape[0]) + 0.5) * px_c - 0.5 * LX)[:, None], ((np.arange(ic.shape[1]) + 0.5) * px_c - 0.5 * LY)[None, :])
    # the blob gate (DESI_BGSANY_2x2x1_MAP.md sec 13): a compact planted IC peak (20 sigma on a real cluster in the faithful
    # twin) is invisible to the cell-scale kurtosis, A(k) and r(k); the smoothed slab's maximum and its pixels above 6 sigma
    # by shell are what see it (a clean run reads <= ~5.5 sigma and 0 everywhere)
    from scipy.ndimage import label as _label
    worst = 0.0
    for lo_, hi_ in ((0, 150), (150, 300), (300, 600), (600, 1000)):
        sel = (Rc >= lo_) & (Rc < hi_) & m_c
        v = ic_s[sel]
        n6 = int(np.sum(np.abs(v) > 6)); nb = int(_label(sel & (np.abs(ic_s) > 6))[1]); worst = max(worst, float(np.abs(v).max()))
        print(f"  IC slab, footprint, R {lo_:4d}-{hi_:4d} Mpc/h: |delta_L/sigma| > 3 in {100 * np.mean(np.abs(v) > 3):.2f}% of pixels, "
              f"excess kurtosis {np.mean((v - v.mean()) ** 4) / np.var(v) ** 2 - 3:+.2f}, std {v.std():.2f}, "
              f"max {np.abs(v).max():.1f} sigma, {n6} pixels > 6 sigma in {nb} blob(s)")
    print(f"  IC slab BLOB GATE: {'PASS' if worst < 6 else 'FAIL'} (max |delta_L/sigma| {worst:.1f}; a planted peak reads 10-45, a clean run <= 5.5)")
    out = Path(__file__).resolve().parent.parent / "results" / f"four_panel_{tag}.png"
    fig.savefig(out, dpi=160, bbox_inches="tight")
    print("saved", out, f"(frame {i}, iteration {it}, galaxy pixel r = {r_pix:.3f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else -1)
