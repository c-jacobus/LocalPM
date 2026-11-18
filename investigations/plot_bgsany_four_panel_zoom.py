"""Zoomed four panels -- the observer's neighbourhood, |x - x_obs|, |y - y_obs| <= R Mpc/h on the equatorial slab -- of a
real-data lightcone MAP (lightcone_map_sharded.py with LH_DATA): the MAP realisation's initial conditions delta_L, its
evolved matter rho_m / rhobar_m on the lightcone, the predicted redshift-space galaxy density delta_g and the observed one
(DESI). Input: the NATIVE-cell frame written by the driver under LA_SNAP_ONLY=native LA_FRAME_DS=1
(slurm/lc_bgsany_snapshot.sbatch -> ms_msl_movie_<TAG>_native/frames.npz: delta_L and the matter slab at the 1.95 Mpc/h
cell, where the movie's frames average 2 x 2 cells); without one, the movie's last frame (coarse IC / matter panels, said
so in the title). Display conventions are plot_bgsany_four_panel.py's, computed on the FULL slab before the crop so every
colour scale means the same as in the full-box figure: cmocean:balance for delta_L (2 Mpc/h smoothing, in units of the
full slab's std, +-3), balance_red reversed with asinh(rho/rhobar) over 0-10 for the matter, balance_blue with
asinh(delta_g) over -1..3 for both galaxy panels at the native cell (no smoothing: the FoG point at the observer);
delta_g = field / gbar(r) - 1 with gbar(r) the model's azimuthal mean in 10 Mpc/h rings. The footprint is outlined on
every panel and greyed on the data panel only. Coordinates are relative to the observer (the Earth symbol at the origin).

    python plot_bgsany_four_panel_zoom.py TAG FOOTPRINT_MASK.npy [R_MPC=200] [FRAMES=native]
        -> figures/four_panel_zoom_<TAG>_R<R>.png / .pdf
    FP_LABEL="DESI DR1 BGS_ANY" names the data panel; ZOOM_DPI (300) the PNG's resolution.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter
from cmap import Colormap

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyppm.balance_cmaps import balance_blue, balance_red  # noqa: E402
from plot_bgsany_four_panel import RUNS, earth_symbol  # noqa: E402  (same rcParams, same observer glyph)

ROOT = Path(__file__).resolve().parent.parent


def load_frame(tag, frames):
    """(ic, dm, gal, data, LX, LY, it, source): the native snapshot's frame if it exists, else the movie's last frame."""
    nat = RUNS / f"ms_msl_movie_{tag}_{frames}"
    if frames and (nat / "frames.npz").exists():
        run, src = nat, None
    else:
        run, src = RUNS / f"ms_msl_movie_{tag}", "movie frame"
    z = np.load(run / "frames.npz")
    meta = json.load(open(run / "meta.json"))
    i = len(meta["meta"]) - 1
    it = meta["meta"][i]["it"]
    ic, dm = z[f"six_ic{i}"].astype(np.float64), z[f"six_dm{i}"].astype(np.float64)
    gal, data = z[f"six_gsm{i}"].astype(np.float64), z[f"six_dsm{i}"].astype(np.float64)
    LX, LY = meta.get("extent", [meta["boxsize"]] * 2)
    dx_ic = LX / ic.shape[0]
    src = (f"native {dx_ic:.2f} $h^{{-1}}$Mpc cell" if src is None else f"{src}: {dx_ic:.2f} $h^{{-1}}$Mpc IC / matter pixels")
    return ic, dm, gal, data, LX, LY, it, src


def crop(a, LX, LY, R, cx, cy):
    """the sub-array whose cell centres lie within [c - R, c + R] on both axes, and its extent relative to the observer."""
    px, py = LX / a.shape[0], LY / a.shape[1]
    i0, i1 = max(int(np.floor((cx - R) / px)), 0), min(int(np.ceil((cx + R) / px)), a.shape[0])
    j0, j1 = max(int(np.floor((cy - R) / py)), 0), min(int(np.ceil((cy + R) / py)), a.shape[1])
    return a[i0:i1, j0:j1], [i0 * px - cx, i1 * px - cx, j0 * py - cy, j1 * py - cy]


def main(tag, mask_path, R=200.0, frames="native"):
    ic, dm, gal, data, LX, LY, it, src = load_frame(tag, frames)
    cx, cy = 0.5 * LX, 0.5 * LY                             # the observer: the box centre (observer_cell = shape / 2)
    m = np.load(mask_path) > 0.5
    assert m.shape == data.shape, (m.shape, data.shape)
    f = data.shape[0] // ic.shape[0]                       # 1 for the native frame, 2 for a movie frame
    m_c = m if f == 1 else m.reshape(ic.shape[0], f, ic.shape[1], f).mean((1, 3)) > 0.5

    # galaxies: delta_g = field / gbar(r) - 1, gbar(r) the model's azimuthal mean in 10 Mpc/h rings (full slab)
    px = LX / data.shape[0]
    xc = (np.arange(data.shape[0]) + 0.5) * px - cx
    yc = (np.arange(data.shape[1]) + 0.5) * px - cy
    Rg = np.hypot(xc[:, None], yc[None, :])
    rb = np.minimum((Rg / 10.0).astype(int), 400)
    gbar = (np.bincount(rb.ravel(), gal.ravel(), 401) / np.maximum(np.bincount(rb.ravel(), None, 401), 1))[rb]
    dg_model, dg_data = gal / gbar - 1.0, np.where(m, data / gbar - 1.0, np.nan)
    win = (np.abs(xc[:, None]) <= R) & (np.abs(yc[None, :]) <= R)
    ok = m & np.isfinite(dg_data) & win
    r_pix = float(np.corrcoef(dg_data[ok], dg_model[ok])[0, 1])
    ok4 = m & win
    s4 = lambda a: gaussian_filter(np.where(np.isfinite(a), a, 0.0), 4.0 / px, mode="wrap")
    r_4 = float(np.corrcoef(s4(dg_data)[ok4], s4(dg_model)[ok4])[0, 1])

    # initial conditions: 2 Mpc/h smoothing, in units of the FULL slab's std, +-3 (the full-box figure's scale)
    px_c = LX / ic.shape[0]
    ic_s = gaussian_filter(ic, 2.0 / px_c, mode="wrap")
    ic_s = ic_s / ic_s.std()
    dm_s = np.arcsinh(dm)
    dm_lo, dm_hi = np.arcsinh(0.0), np.arcsinh(10.0)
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
        a_w, ext = crop(a, LX, LY, R, cx, cy)
        im = ax.imshow(a_w.T, origin="lower", extent=ext, cmap=cm, vmin=lo, vmax=hi, interpolation="nearest")
        ims.append(im)
        mk_w, extm = crop(mk.astype(float), LX, LY, R, cx, cy)
        pxm = LX / mk.shape[0]
        ax.contour(extm[0] + (np.arange(mk_w.shape[0]) + 0.5) * pxm, extm[2] + (np.arange(mk_w.shape[1]) + 0.5) * pxm,
                   mk_w.T, levels=[0.5], colors=cc, linewidths=0.7)
        earth_symbol(ax, 0.0, 0.0, size=17)
        ax.set_title(title, fontsize=12.5)
        ax.set_aspect("equal")
        ax.set_xlim(-R, R); ax.set_ylim(-R, R)
    for ax in axs[1]:
        ax.set_xlabel(r"$x - x_\oplus\quad[h^{-1}\,\mathrm{Mpc}]$")
    for ax in axs[:, 0]:
        ax.set_ylabel(r"$y - y_\oplus\quad[h^{-1}\,\mathrm{Mpc}]$")
    cb = fig.colorbar(ims[0], ax=axs[0, 0], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
    cb.set_ticks([-3, -2, -1, 0, 1, 2, 3]); cb.set_label(r"$\delta_L / \sigma$ (2 $h^{-1}$Mpc smoothing; $\sigma$ of the full slab)")
    cb = fig.colorbar(ims[1], ax=axs[0, 1], orientation="horizontal", fraction=0.045, pad=0.03, aspect=35)
    tv = [0, 1, 3, 10]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
    cb.set_label(r"$\rho_m / \hat{\rho}_m$")
    cb = fig.colorbar(ims[3], ax=list(axs[1]), orientation="horizontal", fraction=0.03, pad=0.03, aspect=70)
    tv = [-1, 0, 1, 3]; cb.set_ticks([np.arcsinh(v) for v in tv]); cb.set_ticklabels([str(v) for v in tv])
    cb.set_label(rf"$\delta_g$ (native {px:.2f} $h^{{-1}}$Mpc cell, no smoothing)")
    # the title sits above the figure's top edge (va="bottom" at y = 1): constrained_layout does not reserve room for a
    # two-line suptitle here and it collided with the panel titles; bbox_inches="tight" takes it into the saved file
    fig.suptitle(f"{tag}: equatorial slab within {R:g} $h^{{-1}}$Mpc of the observer ($\\oplus$), {src}, footprint outlined;\n"
                 rf"galaxy panels inside the footprint: pixel correlation $r = {r_pix:.2f}$ (native cell), ${r_4:.2f}$ (4 $h^{{-1}}$Mpc smoothing)",
                 fontsize=12, y=1.0, va="bottom")
    out = ROOT / "figures" / f"four_panel_zoom_{tag}_R{R:g}"
    fig.savefig(out.with_suffix(".png"), dpi=int(os.environ.get("ZOOM_DPI", 300)), bbox_inches="tight")
    fig.savefig(out.with_suffix(".pdf"), bbox_inches="tight")
    n_in = int(ok.sum())
    print(f"saved {out}.png/.pdf  (iteration {it}; {src}; window +-{R:g} Mpc/h = {int(2 * R / px_c)} IC/matter px, "
          f"{int(2 * R / px)} galaxy px across; {n_in} footprint pixels in the window; galaxy pixel r = {r_pix:.3f}, 4 Mpc/h r = {r_4:.3f})")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 200.0,
         sys.argv[4] if len(sys.argv) > 4 else "native")
