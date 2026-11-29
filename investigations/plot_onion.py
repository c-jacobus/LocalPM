"""Figures of the graded lightcone onion (onion_forward.py): the composite slab through the observer at successive zooms -- each tier
shown on its science shell only, tier radii dotted -- and the seam profiles against the parent tier.

    ON_LAYOUT=full python plot_onion.py      -> figures/onion_<layout>_composite.png, figures/onion_<layout>_seams.png
"""
import json
import os
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from hyppm.plotting.style import use_prd_style
from hyppm import balance_cmaps as BC

use_prd_style()
LAYOUT = os.environ.get("ON_LAYOUT", "pilot")
D = Path(os.environ.get("ON_OUT", f"/pscratch/sd/c/cjacobus/hyppm_runs/onion/{LAYOUT}"))
rec = json.load(open(D / "onion_record.json"))
T = rec["tiers"]
S = [onp.load(D / f"tier{t['tier']}_slabs.npz") for t in T]
cmap = BC.balance_red().reversed().to_mpl()
PLANE = os.environ.get("ON_PLANE", "xy")
rs = [t["r_science"] for t in T]


def composite(ax, half, norm):
    """each tier on r in (its child's science radius, its own], finest last; a tier's cells outside its shell are masked."""
    im = None
    for i, (t, s) in enumerate(zip(T, S)):
        n, dx = int(s["n"]), float(s["dx"])
        hb = n * dx / 2
        if i and rs[i] < half / 400:                       # the tier is smaller than a pixel at this zoom
            continue
        a = s[PLANE]
        c = (onp.arange(n) + 0.5) * dx - hb
        r = onp.sqrt(c[:, None] ** 2 + c[None, :] ** 2)
        lo = rs[i + 1] if i + 1 < len(T) else -1.0
        msk = (r > rs[i]) | (r <= lo)
        sel = abs(c) <= half * 1.01
        img = onp.ma.masked_where(msk[onp.ix_(sel, sel)], a[onp.ix_(sel, sel)] + 1e-3)
        e = [c[sel][0] - dx / 2, c[sel][-1] + dx / 2]
        im = ax.imshow(img.T, origin="lower", extent=e + e, cmap=cmap, norm=norm, interpolation="nearest")
    th = onp.linspace(0, 2 * onp.pi, 400)
    for i, r_ in enumerate(rs):
        if r_ < half * 1.4:
            ax.plot(r_ * onp.cos(th), r_ * onp.sin(th), color="w", lw=0.5, ls=":")
    ax.set_xlim(-half, half); ax.set_ylim(-half, half)
    ax.set_aspect("equal")
    return im


halves = [rs[0] * 1.02] + [r_ * 1.6 for r_ in rs[1:]]
fig, axs = plt.subplots(1, len(halves), figsize=(5.2 * len(halves), 5.4), constrained_layout=True)
norm = LogNorm(0.15, 30.0)
for ax, h in zip(onp.atleast_1d(axs), halves):
    im = composite(ax, h, norm)
    ax.set_xlabel(r"$x\ [h^{-1}\,\mathrm{Mpc}]$")
    ax.set_title(r"$|x|, |y| < %.0f\ h^{-1}\,\mathrm{Mpc}$" % h)
onp.atleast_1d(axs)[0].set_ylabel(r"$y\ [h^{-1}\,\mathrm{Mpc}]$")
fig.colorbar(im, ax=axs, shrink=0.85, label=r"$\rho / \bar\rho$ (lightcone, %.0f $h^{-1}$Mpc slab)" % float(S[0]["thick_mpc"]))
out = REPO / "figures" / f"onion_{LAYOUT}_composite.png"
fig.savefig(out, dpi=200)
print("wrote", out)

# ---- seams: each child (block-averaged to its parent's cells) against its parent, by distance to the child's faces
kids = [t for t in T if "seam_vs_parent" in t]
if kids:
    keys = [k for k in kids[0]["seam_vs_parent"] if k != "raw"]
    fig, axs = plt.subplots(1, len(keys), figsize=(5.0 * len(keys), 3.9), constrained_layout=True, squeeze=False)
    cols = [BC.balance_red().to_mpl()(v) for v in onp.linspace(0.35, 0.9, len(kids))]
    for ax, k in zip(axs[0], keys):
        for t, c in zip(kids, cols):
            row = t["seam_vs_parent"][k]
            x = [0.5 * (q["d_lo"] + q["d_hi"]) for q in row]
            ax.loglog(x, [max(q["one_minus_r"], 1e-9) for q in row], "o-", color=c, ms=3, lw=1.0,
                      label=r"%d per $h^{-1}$Gpc in %d" % (t["n_per_gpc"], t["n_per_gpc"] // 2))
            ax.axvline(t["box_mpc"] / 2 - t["r_science"], color=c, lw=0.6, ls=":")
        ax.set_xlabel(r"distance to the child box's faces $[h^{-1}\,\mathrm{Mpc}]$")
        ax.set_title(r"both smoothed, $\sigma = %s$ parent cells" % k.replace("smoothed", ""))
    axs[0][0].set_ylabel(r"$1 - r$ (child vs parent field)")
    axs[0][0].legend(frameon=False, fontsize=8)
    out = REPO / "figures" / f"onion_{LAYOUT}_seams.png"
    fig.savefig(out, dpi=200)
    print("wrote", out)
