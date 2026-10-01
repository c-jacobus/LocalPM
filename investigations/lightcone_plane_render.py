"""Full-page circular renders of the lightcone plane (`lightcone_mosaic.py` with LC_OBS=center), one
figure per field, in the layout of ATLAS/Visualizations.ipynb (cell 1: circle filling the page width,
thick border with inward angular ticks, dashed range rings labelled in a white box, colorbar centred
beneath, cmr10) and this project's colour schemes (cmocean:balance for the initial overdensity; the
balance-derived red/blue halves, `balance_cmaps.py`, for dark matter and galaxies).

Panels (the plane through the observer):
  Initial Conditions   delta_IC / sigma, Gaussian-smoothed 2 Mpc/h, +-3 sigma
  Dark Matter          rho / rho_bar on the (real-space) lightcone, asinh 0..10
  Galaxies             delta_g on the redshift-space lightcone (collapse tracer evolved with D(a),
                       radial RSD + FoG), relative to the lightcone's own mean at each radius

usage: python lightcone_plane_render.py      (reads LC_* like lightcone_mosaic.py)
"""
import os
import sys
from pathlib import Path

import numpy as onp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hyppm.lightcone import lightcone_mosaic as LM

RINGS_Z = tuple(float(v) for v in os.environ.get("LC_RINGS_Z", "0.1,0.2,0.3").split(","))
SLAB = 3                  # cells averaged across the observer plane (dark matter, galaxies)
BORDER_LW = 1.30
TAG = os.environ.get("LC_TAG", "lightcone_plane4")
# comoving | dl (luminosity distance (1+z) d_C) | proper (proper distance at emission a d_C: peaks near
# z ~ 1.6 and then DECREASES, so only the near branch up to its maximum is drawn) | travel (c x lookback time)
RADIAL = os.environ.get("LC_RADIAL", "comoving")


def _r_of_z():
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jax, jnp, M = LM._jax()
    T = LM.tables(M.hc.build_cosmo(), M)
    return lambda z: float(onp.interp(1.0 / (1.0 + z), T["a"], T["r"]))


def _dist_tables(kind):
    """(d_C, d_X) on the lightcone table, d_X increasing with d_C over the branch that is drawn."""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")
    jax, jnp, M = LM._jax()
    T = LM.tables(M.hc.build_cosmo(), M)
    a, r = onp.asarray(T["a"])[::-1], onp.asarray(T["r"])[::-1]    # a decreasing, r = d_C increasing
    if kind == "dl":
        dX = r / a
    elif kind == "proper":
        dX = r * a
        cut = int(onp.argmax(dX)) + 1                                 # the near branch only
        a, r, dX = a[:cut], r[:cut], dX[:cut]
    elif kind == "travel":                                            # int a d_eta, d_eta = dr (c = 1)
        dX = onp.concatenate([[0.0], onp.cumsum(0.5 * (a[1:] + a[:-1]) * onp.diff(r))])
    else:
        raise ValueError(kind)
    return r, dX, 1.0 / a - 1.0


def to_radial(img, ext, dx, R, dC_tab, dL_tab):
    """Remap a comoving-plane image (img[i, j] at x = ext[0] + (i + 0.5) dx, y likewise) so that the
    radius is another distance d_X(d_C): an output pixel at (d_X, theta) samples the comoving image at
    d_C(d_X) along the same direction. Returns the image, its extent and the circle radius in d_X."""
    from scipy.ndimage import map_coordinates
    RL = float(onp.interp(min(R, dC_tab[-1]), dC_tab, dL_tab))
    n = img.shape[0]
    c = (onp.arange(n) + 0.5) / n * 2 * RL - RL
    XO, YO = onp.meshgrid(c, c, indexing="ij")
    rl = onp.hypot(XO, YO)
    sc = onp.interp(rl, dL_tab, dC_tab) / onp.maximum(rl, 1e-9)
    i = (XO * sc - ext[0]) / dx - 0.5
    j = (YO * sc - ext[2]) / dx - 0.5
    out = map_coordinates(img, [i, j], order=1, mode="nearest")
    return out, [-RL, RL, -RL, RL], RL


def circle_figure(img, extent, R, cmap, vmin, vmax, ticks, ticklabels, title, subtitle, cb_label, out,
                  rings=(), ring_labels=(), lab_deg=118.0, label_outline=2.2, cross_color="white"):
    """label_outline: black outline width of the ring labels (thin on bright fields, 0 = none);
    cross_color: the observer crosshair (white on dark fields, black on the diverging IC map)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.patches as patches
    import matplotlib.patheffects as pe
    plt.rcParams.update({"text.usetex": False, "font.family": "serif",
                         "font.serif": ["cmr10", "Times New Roman", "DejaVu Serif"],
                         "mathtext.fontset": "cm", "axes.formatter.use_mathtext": True,
                         "axes.unicode_minus": False, "font.size": 14, "xtick.labelsize": 12,
                         "ytick.labelsize": 12})
    FIG_W = 8.50
    M_L = M_R = 0.45
    D = FIG_W - M_L - M_R
    TITLE_PAD, SUB_PAD = 0.62, 0.30
    CB_GAP, CB_H, CB_W = 0.46, 0.20, 0.55 * D
    M_T, M_B = 0.34, 0.92
    y_cb = M_B
    y_circ = y_cb + CB_H + CB_GAP
    FIG_H = y_circ + D + SUB_PAD + TITLE_PAD + M_T
    fig = plt.figure(figsize=(FIG_W, FIG_H), dpi=300)
    to_frac = lambda r: [r[0] / FIG_W, r[1] / FIG_H, r[2] / FIG_W, r[3] / FIG_H]
    ax = fig.add_axes(to_frac([M_L, y_circ, D, D]))
    im = ax.imshow(img.T, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, extent=extent,
                   aspect="equal", interpolation="nearest")
    im.set_clip_path(patches.Circle((0, 0), R, transform=ax.transData))
    ax.add_patch(patches.Circle((0, 0), R, facecolor="none", edgecolor="k", lw=BORDER_LW, zorder=5))
    ax.set_xlim(-R * 1.02, R * 1.02)
    ax.set_ylim(-R * 1.02, R * 1.02)
    ax.set_axis_off()
    fig.canvas.draw()
    inv = ax.transData.inverted()
    for r, lab in zip(rings, ring_labels):
        th_l = 180.0 - lab_deg if "max" in lab else lab_deg          # the turnover ring: label opposite
        r_l = 0.90 * r if "max" in lab else r                          # the edge ring's label sits inside the disk
        t = ax.text(r_l * onp.cos(onp.radians(th_l)), r_l * onp.sin(onp.radians(th_l)), lab,
                    ha="center", va="center", fontsize=13, color="white", zorder=7,
                    path_effects=([pe.withStroke(linewidth=label_outline, foreground="black")]    # outline
                                  if label_outline > 0 else [])
                                 + [pe.withStroke(linewidth=0.35, foreground="white")])  # slight emboldening
        # the ring is dashed everywhere except where it passes through the label (padded box)
        bb = t.get_window_extent(renderer=fig.canvas.get_renderer()).expanded(1.10, 1.35)
        (x0, y0), (x1, y1) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        th = onp.linspace(0.0, 360.0, 7201)
        xs, ys = r * onp.cos(onp.radians(th)), r * onp.sin(onp.radians(th))
        hit = th[(xs >= x0) & (xs <= x1) & (ys >= y0) & (ys <= y1)]
        t1, t2 = (hit.max(), hit.min() + 360.0) if hit.size else (0.0, 360.0)
        ax.add_patch(patches.Arc((0, 0), 2 * r, 2 * r, theta1=t1, theta2=t2, edgecolor="0.85", lw=0.9,
                                 ls=(0, (5, 4)), zorder=4))
    for deg in range(0, 360, 10):
        major = (deg % 30 == 0)
        th = onp.radians(deg)
        r_in = R * (1.0 - (0.030 if major else 0.016))
        ax.plot([r_in * onp.cos(th), R * onp.cos(th)], [r_in * onp.sin(th), R * onp.sin(th)],
                color="k", lw=BORDER_LW if major else 0.7, solid_capstyle="butt", zorder=6)
    ax.plot([0], [0], marker="+", color=cross_color, ms=9, mew=1.2, zorder=8)        # the observer
    fig.text(0.5, (y_circ + D + SUB_PAD + 0.10) / FIG_H, title, ha="center", va="bottom", fontsize=22)
    fig.text(0.5, (y_circ + D + 0.08) / FIG_H, subtitle, ha="center", va="bottom", fontsize=13,
             color="#52514e")
    cax = fig.add_axes(to_frac([M_L + (D - CB_W) / 2, y_cb, CB_W, CB_H]))
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks)
    cb.set_ticklabels(ticklabels)
    cb.set_label(cb_label, fontsize=16, labelpad=9)
    cb.outline.set_linewidth(BORDER_LW)
    cax.tick_params(length=4, width=1.0, labelsize=12)
    fig.savefig(out, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved", out, flush=True)


def main():
    from scipy.ndimage import gaussian_filter
    from cmap import Colormap
    from hyppm.balance_cmaps import balance_blue, balance_red
    dx = LM.DX()
    obs = LM.obs_global()
    iz = int(round(obs[2] / dx))
    R = float(min(obs[0], obs[1]))
    ext = [-obs[0], LM.NX * dx - obs[0], -obs[1], LM.NY * dx - obs[1]]
    r_of_z = _r_of_z()
    rings = [r_of_z(z) for z in RINGS_Z]
    rlabs = [f"$z={z:g}$" for z in RINGS_Z]
    sub = (rf"{LM.NCH}$\times${LM.NCH}$\times$1 split-gravity mosaic  $|$  "
           rf"{LM.NX*dx/1000:.0f} Gpc/$h$ plane  $|$  dx = {dx:.2f} Mpc/$h$")
    out = LM.REPO / "results"
    if RADIAL != "comoving":
        dC_tab, dL_tab, z_tab = _dist_tables(RADIAL)
        keep = [i for i, rc in enumerate(rings) if rc <= dC_tab[-1]]
        rings = [float(onp.interp(rings[i], dC_tab, dL_tab)) for i in keep]
        rlabs = [rlabs[i] for i in keep]
        if RADIAL == "proper" and R > dC_tab[-1]:                     # mark the turnover: the disk's edge
            rings.append(float(dL_tab[-1]) * 0.999)
            rlabs.append(rf"$z={z_tab[-1]:.2f}$ (max $d_P$)")
        sub = sub + {"dl": r"  $|$  radius: luminosity distance $d_L=(1+z)\,d_C$",
                     "proper": r"  $|$  radius: proper distance at emission $a\,d_C$",
                     "travel": r"  $|$  radius: light-travel distance $c\,(t_0-t_e)$"}[RADIAL]

    def panel(img, *a, **kw):
        if RADIAL != "comoving":
            im2, ext2, R2 = to_radial(img, ext, dx, R, dC_tab, dL_tab)
            return circle_figure(im2, ext2, R2, *a, **kw)
        return circle_figure(img, ext, R, *a, **kw)
    X = (onp.arange(LM.NX) + 0.5) * dx - obs[0]
    Y = (onp.arange(LM.NY) + 0.5) * dx - obs[1]
    rr = onp.sqrt(X[:, None] ** 2 + Y[None, :] ** 2)                    # the plane contains the observer

    # Initial conditions: the linear field (unit growth) through the observer plane
    if (LM.OUT / "dL.npy").exists():
        dL = onp.asarray(onp.load(LM.OUT / "dL.npy", mmap_mode="r")[:, :, iz], dtype=onp.float64)
    else:                                   # chunked ICs (lightcone_big.py): the plane from each chunk's core
        dL = onp.zeros((LM.NX, LM.NY))
        for cx in range(LM.NCH):
            for cy in range(LM.NCH):
                a = onp.load(LM.OUT / f"ic_dL_{cx}{cy}.npy", mmap_mode="r")
                dL[cx * LM.C:(cx + 1) * LM.C, cy * LM.C:(cy + 1) * LM.C] = \
                    a[LM.B:LM.B + LM.C, LM.B:LM.B + LM.C, LM.B + iz]
    ic = gaussian_filter(dL, 2.0 / dx, mode="wrap")
    ic = ic / ic.std()
    panel(ic, Colormap("cmocean:balance").to_mpl(N=1024), -3, 3, [-3, -2, -1, 0, 1, 2, 3],
                  ["-3", "-2", "-1", "0", "1", "2", "3"], "Initial Conditions", sub,
                  r"$\delta_{\rm IC}/\sigma$  (smoothed 2 $h^{-1}$Mpc)", out / f"{TAG}_ic.png", cross_color="black")

    slab = lambda f: onp.asarray(onp.load(LM.OUT / f"glob_{f}.npy", mmap_mode="r")
                                 [:, :, iz - SLAB // 2: iz + SLAB // 2 + 1], dtype=onp.float64).mean(-1)
    # Dark matter on the lightcone (mean 1 by construction: one particle per cell)
    dm = gaussian_filter(slab("m_lc_real"), 0.5, mode="wrap")
    panel(onp.arcsinh(dm), balance_red().reversed().to_mpl(), 0, onp.arcsinh(10),
                  onp.arcsinh([0, 1, 3, 10]), ["0", "1", "3", "10"], "Dark Matter",
                  sub + r"  $|$  lightcone, real space",
                  r"$\rho/\bar\rho$", out / f"{TAG}_dm.png", rings, rlabs, label_outline=0.8)
    # Galaxies: overdensity relative to the lightcone's own mean at that radius (the tracer evolves)
    g = slab("g_evo_rsd")
    rb = onp.linspace(0, rr.max() + 1, 60)
    idx = onp.digitize(rr, rb) - 1
    nbar = onp.bincount(idx.ravel(), g.ravel(), minlength=len(rb)) / onp.maximum(
        onp.bincount(idx.ravel(), minlength=len(rb)), 1)
    dg = g / onp.maximum(nbar[idx], 1e-12) - 1.0
    dg = gaussian_filter(dg, 0.5, mode="wrap")
    panel(onp.arcsinh(dg), balance_blue().to_mpl(), onp.arcsinh(-1), onp.arcsinh(10),
                  onp.arcsinh([-1, 0, 1, 3, 10]), ["-1", "0", "1", "3", "10"], "Galaxies",
                  sub + r"  $|$  lightcone, redshift space",
                  r"$\delta_g$", out / f"{TAG}_gal.png", rings, rlabs)


if __name__ == "__main__":
    main()
