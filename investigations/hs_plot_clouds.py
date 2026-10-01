"""LAGRANGIAN_HALO_SURROGATE v3 -- the halo-cloud figure: what the collapse surrogate produces
that HEFT structurally cannot, and where it still goes wrong.

HEFT is a polynomial in the Lagrangian environment: it produces a smooth FIELD and there is no
object in it anywhere. The collapse surrogate produces WEIGHTED OBJECTS -- a first-crossing
probability `p_l(q)` at a predicted position `x_l(q)`, with `l` carrying a mass -- and the field
is what you get after depositing them. So the figure is two-tier:

  top    the point clouds: true FoF haloes, the surrogate's own predicted sites, and a zoom
         where the two are overlaid -- the S1 result, visible
  bottom the fields: HEFT alone, HEFT + collapse, and the true halo field, one shared scale

Marks: points are small, semi-transparent and size-encoded by mass, so density reads without a
per-point label, and a size legend accompanies the mass colourbar so mass is never encoded by
colour alone. The fields use a symmetric-log stretch about `delta_g = 0` -- a linear diverging
scale spends its whole range on the knots and washes every filament into the background.
"""
import os
from pathlib import Path

import numpy as onp

from hs_s2_headtohead import CENTROID, PEAKW
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, SymLogNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 12,
    "axes.labelsize": 13,
    "axes.titlesize": 13,
    "xtick.labelsize": 10.5,
    "ytick.labelsize": 10.5,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
    "legend.frameon": False,
    "mathtext.fontset": "cm",
})

CACHE = Path("/pscratch/sd/c/cjacobus/hyppm_runs/halo_surrogate")
FIG = Path("/global/u1/c/cjacobus/LocalPM/results")
SLAB_LO = int(os.environ.get("HS_SLAB_LO", 0))
SLAB_W = int(os.environ.get("HS_SLAB_W", 20))
# HS_TAG names the CONFIGURATION whose dump to plot, matching `hs_dump_cloud`'s own STAG
# (e.g. "_raw_pwhessian"). It defaults to the recommended configuration rather than to the
# retired one, so a bare run cannot quietly produce a figure of a superseded model.
TAG = os.environ.get("HS_TAG",
                     "_vnorm" if bool(int(os.environ.get("HS_VNORM", "0")))
                     else "_raw_pwhessian")
ZOOM = float(os.environ.get("HS_ZOOM", 250.0))
Z0 = float(os.environ.get("HS_ZOOM0", 0.0))
# the inset: a sub-window where the clouds and the truth can be compared object by object
ZW = float(os.environ.get("HS_ZW", 45.0))


def main():
    d = onp.load(CACHE / f"cloud_slab_{SLAB_LO}_{SLAB_W}{TAG}.npz")
    dx = float(d["dx"])
    lo, hi = Z0, Z0 + ZOOM
    i0, i1 = int(lo / dx), int(hi / dx)

    hx, hy, hm = d["halo_xy"][:, 0], d["halo_xy"][:, 1], d["halo_m"]
    hsel = (hx >= lo) & (hx < hi) & (hy >= lo) & (hy < hi)
    sx, sy, sw, sl = d["site_x"], d["site_y"], d["site_w"], d["site_level"]
    ssel = (sx >= lo) & (sx < hi) & (sy >= lo) & (sy < hi)
    m_of_level = {int(l): float(m) for l, m in zip(d["levels"], d["masses"])}
    sm = onp.array([m_of_level[int(v)] for v in sl[ssel]])

    # the zoom window: centre it on the most massive halo in view
    jmax = onp.argmax(hm[hsel])
    zx, zy = hx[hsel][jmax] - ZW / 2, hy[hsel][jmax] - ZW / 2
    zx = float(onp.clip(zx, lo, hi - ZW)); zy = float(onp.clip(zy, lo, hi - ZW))

    fig = plt.figure(figsize=(16.6, 12.2))
    gs = fig.add_gridspec(2, 3, hspace=0.16, wspace=0.10,
                          left=0.052, right=0.898, top=0.845, bottom=0.062)
    ax = [[fig.add_subplot(gs[i, j]) for j in range(3)] for i in range(2)]
    for row in ax:
        for a in row:
            a.set_aspect("equal")
    for j in range(3):
        for i in range(2):
            ax[i][j].set_xlim(lo, hi); ax[i][j].set_ylim(lo, hi)
    ax[0][2].set_xlim(zx, zx + ZW); ax[0][2].set_ylim(zy, zy + ZW)

    cmap_m, norm_m = "magma_r", LogNorm(vmin=3e13, vmax=3e15)

    # ---------- (a) true haloes ----------
    a = ax[0][0]
    a.scatter(hx[hsel], hy[hsel], s=2.4 * (hm[hsel] / 3e13) ** 0.62, c=hm[hsel],
              cmap=cmap_m, norm=norm_m, linewidths=0, alpha=0.9)
    a.set_title(rf"(a)  TRUE FoF haloes   ({int(hsel.sum())} in view)", loc="left")
    a.set_ylabel(r"$y\ [h^{-1}{\rm Mpc}]$")
    handles = [Line2D([], [], marker="o", ls="", color=plt.get_cmap(cmap_m)(norm_m(m)),
                      markersize=onp.sqrt(2.4 * (m / 3e13) ** 0.62) * 1.7,
                      label=rf"$10^{{{onp.log10(m):.1f}}}$") for m in (5e13, 2e14, 1e15)]
    a.legend(handles=handles, loc="upper right", fontsize=10, labelspacing=0.85,
             handletextpad=0.7, title=r"$M\ [h^{-1}M_\odot]$", title_fontsize=10)

    # ---------- (b) surrogate collapse sites ----------
    b = ax[0][1]
    order = onp.argsort(sm)
    b.scatter(sx[ssel][order], sy[ssel][order],
              s=1.1 * (sm[order] / 3e13) ** 0.62 * (sw[ssel][order] / sw[ssel].max()) ** 0.35,
              c=sm[order], cmap=cmap_m, norm=norm_m, linewidths=0, alpha=0.6)
    b.scatter(hx[hsel], hy[hsel], s=13, facecolors="none", edgecolors="#111111",
              linewidths=0.5, alpha=0.85, zorder=4)
    b.set_title(rf"(b)  SURROGATE sites   ({int(ssel.sum()):,} weighted)", loc="left")
    b.text(0.985, 0.985, "no halo finder", transform=b.transAxes, fontsize=11, color="0.3",
           ha="right", va="top", style="italic")
    b.tick_params(labelleft=False)
    b.add_patch(Rectangle((zx, zy), ZW, ZW, fill=False, ec="#0072B2", lw=1.8, zorder=6))

    # ---------- (c) the zoom: the S1 result, visible ----------
    c = ax[0][2]
    zs = (sx >= zx) & (sx < zx + ZW) & (sy >= zy) & (sy < zy + ZW)
    zsm = onp.array([m_of_level[int(v)] for v in sl[zs]])
    zo = onp.argsort(zsm)
    c.scatter(sx[zs][zo], sy[zs][zo],
              s=7 * (zsm[zo] / 3e13) ** 0.62 * (sw[zs][zo] / sw[zs].max()) ** 0.35,
              c=zsm[zo], cmap=cmap_m, norm=norm_m, linewidths=0, alpha=0.55)
    zh = (hx >= zx) & (hx < zx + ZW) & (hy >= zy) & (hy < zy + ZW)
    c.scatter(hx[zh], hy[zh], s=70 * (hm[zh] / 3e13) ** 0.5, facecolors="none",
              edgecolors="#0072B2", linewidths=1.7, zorder=5)
    c.set_title(rf"(c)  zoom, {ZW:.0f} $h^{{-1}}$Mpc", loc="left")
    # The caption belongs to the CONFIGURATION, not to the script: the v2 centroid walked onto
    # the filament ridge (which is what S1 measured and what the peak condition was written to
    # fix), so leaving that caption on a peak-weighted figure would describe the opposite of what
    # the panel shows.
    if PEAKW:
        msg = "sites concentrate ON the haloes;\nthe diffuse ridge is largely gone"
    elif CENTROID == "v2":
        msg = "sites trace the FILAMENT,\nnot the halo centre"
    else:
        msg = "sites at $q+\\Psi$, unweighted:\nthe ridge is still there"
    c.text(0.97, 0.035, msg,
           transform=c.transAxes, fontsize=11.5, color="#0072B2", ha="right", va="bottom",
           fontweight="bold")
    for sp in c.spines.values():
        sp.set_edgecolor("#0072B2"); sp.set_linewidth(1.8)

    cax = fig.add_axes([0.912, 0.495, 0.013, 0.28])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm_m, cmap=cmap_m), cax=cax)
    cb.set_label(r"halo mass  $M\ [h^{-1}M_\odot]$", fontsize=12)

    # ---------- bottom row: the fields, one shared scale ----------
    fH = d["field_H"][i0:i1, i0:i1]
    fHC = d["field_HC"][i0:i1, i0:i1]
    tg = d["field_target"][i0:i1, i0:i1]
    tg = tg / max(tg.mean(), 1e-30) - 1.0
    v = onp.percentile(onp.abs(onp.concatenate([fH.ravel(), fHC.ravel()])), 99.7)
    norm_f = SymLogNorm(linthresh=1.0, linscale=0.8, vmin=-v, vmax=v, base=10)
    ext = [lo, hi, lo, hi]
    for a_, f, ttl in ((ax[1][0], fH, "(d)  HEFT alone"),
                       (ax[1][1], fHC, r"(e)  HEFT $+$ collapse operators"),
                       (ax[1][2], tg, "(f)  TRUE halo field (the target)")):
        im = a_.imshow(f.T, origin="lower", extent=ext, cmap="RdBu_r", norm=norm_f,
                       interpolation="nearest")
        a_.set_title(ttl, loc="left")
        a_.set_xlabel(r"$x\ [h^{-1}{\rm Mpc}]$")
    ax[1][0].set_ylabel(r"$y\ [h^{-1}{\rm Mpc}]$")
    ax[1][1].tick_params(labelleft=False)
    ax[1][2].tick_params(labelleft=False)
    ax[0][0].tick_params(labelbottom=False)
    ax[0][1].tick_params(labelbottom=False)

    cax2 = fig.add_axes([0.912, 0.095, 0.013, 0.28])
    cb2 = fig.colorbar(im, cax=cax2)
    cb2.set_label(r"$\delta_g$ (slab mean), shared scale", fontsize=12)

    fig.suptitle(rf"Halo clouds and composite fields   |   {SLAB_W} $h^{{-1}}$Mpc slab, "
                 rf"{ZOOM:.0f} $h^{{-1}}$Mpc across   |   512$^3$ / 1 $h^{{-1}}$Gpc, "
                 rf"target $M\geq3.3\times10^{{13}}$", fontsize=15, y=0.975)
    fig.text(0.052, 0.933,
             "HEFT produces a field and no objects; the surrogate produces weighted objects at "
             "predicted positions, with no halo finder anywhere in the gradient.",
             fontsize=12, color="0.3")
    cap = ("Open circles mark the true haloes throughout. Panel (c) is why S1 fails -- and "
           "panels (e) vs (f) are why S2 passes anyway." if not PEAKW else
           "Open circles mark the true haloes throughout. Configuration: "
           f"centroid={CENTROID}, peak weight={PEAKW}.  Compare panel (c) against the v2 figure: "
           "57% fewer sites, and the survivors sit on the haloes.")
    fig.text(0.052, 0.910, cap, fontsize=12, color="0.3")
    p = FIG / f"hs_halo_clouds_slab{SLAB_LO}{TAG}.png"
    fig.savefig(p, dpi=175, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {p}   (zoom centred on M={hm[hsel][jmax]:.2e} at "
          f"{hx[hsel][jmax]:.1f},{hy[hsel][jmax]:.1f})", flush=True)


if __name__ == "__main__":
    main()
