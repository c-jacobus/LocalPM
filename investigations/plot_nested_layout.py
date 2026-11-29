"""Composite of a nested-tier lightcone (gate_nested_layout.py NL=3tier slices): the observer-plane slab of every tier, each drawn at its
own resolution -- left: every tier's whole box (apron included) side by side; right: the composite, every tier shown only on its science
region (hyppm.lightcone.nested.Nested.masks), finer tiers on top. Matter density, log colour scale. -> figures/nested_lightcone_<NL>.png"""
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
NL = os.environ.get("NL", "3tier")
z = onp.load(Path(os.environ.get("NEST_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/nested_ic")) / f"layout_{NL}_slices.npz")
nt = sum(1 for k in z.files if k.startswith("m"))
cmap = BC.balance_red().reversed().to_mpl()          # black -> red -> off-white: the DM density orientation
norm = LogNorm(0.2, 30.0)
ext = []
for i in range(nt):
    L = z[f"m{i}"].shape[0] * float(z[f"dx{i}"])
    ext.append((-L / 2, L / 2, -L / 2, L / 2))                       # concentric boxes: the observer at the centre of each
# the science masks, recomputed here per tier (apron in Mpc/h per tier: PN_APRON, outermost first; a tier gives up what its child covers)
AP = [float(v) for v in os.environ.get("PN_APRON", "0,250,150").split(",")][:nt]
W = []
for i in range(nt):
    n, dx = z[f"m{i}"].shape[0], float(z[f"dx{i}"])
    c = (onp.arange(n) + 0.5) * dx
    w1 = ((onp.minimum(c, n * dx - c) - (AP[i] if i else 0.0)) >= 0).astype(float)
    W.append(w1[:, None] * w1[None, :])
for i in range(1, nt):
    hp = z[f"m{i - 1}"].shape[0] * float(z[f"dx{i - 1}"]) / 2
    hc = z[f"m{i}"].shape[0] * float(z[f"dx{i}"]) / 2 - AP[i]
    cp = (onp.arange(z[f"m{i - 1}"].shape[0]) + 0.5) * float(z[f"dx{i - 1}"]) - hp
    ins = (abs(cp) < hc).astype(float)
    W[i - 1] = W[i - 1] * (1 - ins[:, None] * ins[None, :])
fig, ax = plt.subplots(1, nt + 1, figsize=(4.2 * (nt + 1), 4.4), constrained_layout=True)
for i in range(nt):
    ax[i].imshow(z[f"m{i}"].T + 1e-3, origin="lower", extent=ext[i], cmap=cmap, norm=norm, interpolation="nearest")
    ax[i].contour(W[i].T, levels=[0.5], extent=ext[i], colors="w", linewidths=0.6)
    ax[i].set_title(rf"tier {i}: $\Delta x = {float(z[f'dx{i}']):.2f}\ h^{{-1}}$Mpc (whole box)")
    ax[i].set_xlabel(r"$x\ [h^{-1}\,\mathrm{Mpc}]$")
a = ax[nt]
for i in range(nt):
    img = onp.ma.masked_where(W[i].T < 0.5, z[f"m{i}"].T + 1e-3)
    im = a.imshow(img, origin="lower", extent=ext[i], cmap=cmap, norm=norm, interpolation="nearest")
a.set_xlim(ext[0][0], ext[0][1]); a.set_ylim(ext[0][2], ext[0][3])
a.set_title("composite: each tier on its science region")
a.set_xlabel(r"$x\ [h^{-1}\,\mathrm{Mpc}]$")
ax[0].set_ylabel(r"$y\ [h^{-1}\,\mathrm{Mpc}]$")
fig.colorbar(im, ax=ax, shrink=0.8, label=r"$\rho / \bar\rho$ (8 $h^{-1}$Mpc slab)")
out = REPO / "figures" / f"nested_lightcone_{NL}.png"
fig.savefig(out, dpi=170)
print("wrote", out)
# the composite alone, zoomed on the tier boundaries
ZH = float(os.environ.get("PN_ZOOM", 1000.0))
fig2, a2 = plt.subplots(1, 1, figsize=(8.5, 8.0), constrained_layout=True)
for i in range(nt):
    im = a2.imshow(onp.ma.masked_where(W[i].T < 0.5, z[f"m{i}"].T + 1e-3), origin="lower", extent=ext[i], cmap=cmap, norm=norm, interpolation="nearest")
for i in range(1, nt):
    hc = z[f"m{i}"].shape[0] * float(z[f"dx{i}"]) / 2 - AP[i]
    a2.plot([-hc, hc, hc, -hc, -hc], [-hc, -hc, hc, hc, -hc], color="w", lw=0.5, ls=":")
a2.set_xlim(-ZH, ZH); a2.set_ylim(-ZH, ZH)
a2.set_xlabel(r"$x\ [h^{-1}\,\mathrm{Mpc}]$"); a2.set_ylabel(r"$y\ [h^{-1}\,\mathrm{Mpc}]$")
a2.set_title("nested tiers, composite (dotted: tier boundaries)")
fig2.colorbar(im, ax=a2, shrink=0.8, label=r"$\rho / \bar\rho$")
out2 = REPO / "figures" / f"nested_lightcone_{NL}_zoom.png"
fig2.savefig(out2, dpi=170)
print("wrote", out2)
