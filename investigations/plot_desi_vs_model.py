"""DESI DR1 BGS galaxy density against the model's predicted galaxy density, side by side, from a real-data
lightcone MAP's movie frames (lightcone_map_sharded.py with LH_DATA): the equatorial slab through the observer
(5 cells about the box mid-plane), both fields as delta_g = field / gbar(r) - 1 (gbar(r) the model's own azimuthal
mean, the normalisation both share), smoothed identically over the footprint only (normalised convolution, so the
footprint edge is not darkened), outside the footprint greyed.

    python plot_desi_vs_model.py TAG FOOTPRINT_MASK.npy [FRAME] [SMOOTH_MPC]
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from hyppm.balance_cmaps import balance_blue  # noqa: E402

RUNS = Path("/pscratch/sd/c/cjacobus/hyppm_runs")
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.top": True, "ytick.right": True, "axes.linewidth": 1.2, "font.size": 12})


def main(tag, mask_path, frame=-1, smooth=8.0):
    run = RUNS / f"ms_msl_movie_{tag}"
    z = np.load(run / "frames.npz")
    meta = json.load(open(run / "meta.json"))
    n = len(meta["meta"])
    i = frame % n
    it = meta["meta"][i]["it"]
    data, model = z[f"six_dsm{i}"].astype(np.float64), z[f"six_gsm{i}"].astype(np.float64)
    LX, LY = meta.get("extent", [meta["boxsize"]] * 2)
    px = LX / data.shape[0]
    m = np.load(mask_path) > 0.5
    assert m.shape == data.shape, (m.shape, data.shape)
    # gbar(r): the model's azimuthal mean in 10 Mpc/h rings about the observer (the box centre)
    xc = (np.arange(data.shape[0]) + 0.5) * px - 0.5 * LX
    yc = (np.arange(data.shape[1]) + 0.5) * px - 0.5 * LY
    R = np.hypot(xc[:, None], yc[None, :])
    rb = np.minimum((R / 10.0).astype(int), 400)
    gbar = (np.bincount(rb.ravel(), model.ravel(), 401) / np.maximum(np.bincount(rb.ravel(), None, 401), 1))[rb]
    dd, dm = data / gbar - 1.0, model / gbar - 1.0
    s = smooth / px
    w = gaussian_filter(m.astype(float), s)
    sm = lambda a: np.where(m, gaussian_filter(np.where(m, a, 0.0), s) / np.maximum(w, 1e-6), np.nan)
    D, P = sm(dd), sm(dm)
    ok = m & np.isfinite(D) & np.isfinite(P)
    r = float(np.corrcoef(D[ok], P[ok])[0, 1])
    lo, hi = -1.0, 3.0
    st = lambda a: np.arcsinh(a)
    cmap = balance_blue().to_mpl().copy()
    cmap.set_bad("0.82")
    fig, axs = plt.subplots(1, 2, figsize=(12.6, 6.6), sharey=True, gridspec_kw=dict(wspace=0.05))
    # DVM_LABEL: the data panel's title (default the first real-data run's sample; "DESI DR1 BGS_ANY" for the 2x2x1 run)
    for ax, a, title in zip(axs, (D, P), (os.environ.get("DVM_LABEL", "DESI DR1 BGS_BRIGHT-21.5"), f"model prediction (MAP iteration {it})")):
        im = ax.imshow(st(a).T, origin="lower", extent=[0, LX, 0, LY], cmap=cmap, vmin=st(lo), vmax=st(hi),
                       interpolation="nearest")
        ax.contour((np.arange(m.shape[0]) + 0.5) * px, (np.arange(m.shape[1]) + 0.5) * px, m.T.astype(float),
                   levels=[0.5], colors="white", linewidths=0.6)
        # the observer: the Earth symbol (white open circle with a plus inside), as plot_bgsany_four_panel.py
        from plot_bgsany_four_panel import earth_symbol
        earth_symbol(ax, 0.5 * LX, 0.5 * LY)
        ax.set_title(title, fontsize=13)
        ax.set_xlabel(r"$x\quad[h^{-1}\,\mathrm{Mpc}]$")
    axs[0].set_ylabel(r"$y\quad[h^{-1}\,\mathrm{Mpc}]$")
    cb = fig.colorbar(im, ax=axs, orientation="horizontal", fraction=0.05, pad=0.12, aspect=50)
    ticks = [-1, 0, 1, 3]
    cb.set_ticks([st(t) for t in ticks]); cb.set_ticklabels([str(t) for t in ticks])
    cb.set_label(rf"$\delta_g$ (redshift space, smoothed {smooth:g} $h^{{-1}}$Mpc; equatorial slab, observer $\oplus$)")
    fig.text(0.5, 0.955, rf"pixel correlation inside the footprint at this smoothing: $r = {r:.2f}$", ha="center",
             fontsize=11, color="0.25")
    out = Path(__file__).resolve().parent.parent / "results" / f"desi_bgs_vs_model_{tag}.png"
    fig.savefig(out, dpi=170, bbox_inches="tight")
    print("saved", out, f"(frame {i}, iteration {it}, r = {r:.3f})")


if __name__ == "__main__":
    a = sys.argv
    main(a[1], a[2], int(a[3]) if len(a) > 3 else -1, float(a[4]) if len(a) > 4 else 8.0)
