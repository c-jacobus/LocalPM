# =============================================================================
# MULTISCALE RUN (2026-11-25): layout B simulated -- the graded light cone of slurm/onion_multiscale.sbatch, translated so the earlier
# run's most massive cluster sits at the observer (the centre); 512 / 1024 / 2048 / 4096 per Gpc/h inside +-1500 / 500 / 125 / 50 h^-1 Mpc;
# every zoom concentric on the centre (the 100 h^-1 Mpc panel = the 4096 tier's region, the 25 h^-1 Mpc panel its core). Slab: xy (the
# cluster's density peak is 0.77 h^-1 Mpc from the centre in this plane, 1.6 h^-1 Mpc off it along z, inside the 7.8 h^-1 Mpc slab).
# (Below: the layout-B preview's notes, kept.)
# LAYOUT B (preview of a proposed tier geometry, drawn from the existing onion run): 512 tier to +-1.5 h^-1 Gpc (dashed), the 1024 tier
# = zoom 1 (+-500 h^-1 Mpc), the 2048 tier = zoom 2 (250 h^-1 Mpc wide), then zooms of 100 and 25 h^-1 Mpc. The existing run's 512 tier
# box is exactly +-1.5 h^-1 Gpc, so its outer 0.5 h^-1 Gpc here is that run's apron (not science data): layout only.
#
# Multi-scale zoom of the graded light cone ("onion", DIFFPM_DESIGN.md sec 20): from the whole R = 5 h^-1 Gpc sphere down to a
# ~7e14 Msun/h cluster 56 h^-1 Mpc from the observer, by factors of 4 in width.
#
# Data (investigations/onion_forward.py, layout "full"): four nested tiers centred on the observer -- 256 per Gpc/h (3.91 h^-1 Mpc
# cells) to r = 5000, 512 inside 1000, 1024 inside 500, 2048 (0.49 h^-1 Mpc) inside 250 h^-1 Mpc; 8 BullFrog steps from 2LPT at
# a = 0.1, FFT-free ICs, Hermite light-cone crossing, matter only. Every panel is the SAME slab: the plane x = 0 through the
# observer, 7.8 h^-1 Mpc thick (the mean of the model's own CIC deposit over the slab), each tier drawn on its own shell --
# so resolution steps up at the dashed squares (half-widths 1000, 500, 250 h^-1 Mpc, labelled by particles per Gpc/h) and redshift grows outward.
# Left: the whole 10 h^-1 Gpc box of the 256 tier as a square (beyond r = 5000 the light cone continues to the corners; past
# chi(a = 0.1) = 6318 h^-1 Mpc the matter is at the 2LPT start). Right: a tower of four zooms, largest at the top, each the white box
# of the panel before it; the last two are centred on the cluster pair, the last on the more massive one.
# Display: pixels finer than the data cells are bilinear in log density (the last zoom is 82 cells wide); one LogNorm for all.
#
#     python make_fig_onion_zoom.py        -> visualizations/onion_zoom.pdf / .png
#
# The shared setup (style, colour map, ink-cropped save) is the notebook's first cell, executed from Visualizations.ipynb.
# =============================================================================
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
HERE_ = Path(__file__).resolve().parent
os.chdir(HERE_)
_nb = json.load(open(HERE_ / "Visualizations.ipynb"))
exec("".join([c for c in _nb["cells"] if c["cell_type"] == "code"][0]["source"]))      # np, plt, DM_CMAP, save, bilinear, TWO, ...

from diffpm.cosmology import Cosmology, QUIJOTE_FIDUCIAL

# ---- format knobs ----------------------------------------------------------------------------------------------------------
ONION = Path(os.environ.get("ONION_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale"))
ROOT64 = Path(os.environ.get("ONION_ROOT_DIR", "/pscratch/sd/c/cjacobus/hyppm_runs/onion/multiscale_root64"))
PLANE = "xy"                              # the slab z = 0: image axes (x, y)
R_BOX = 5000.0                            # the 256 tier's box half-width (square panel)
CLUSTER = (-42.7, 36.4)                   # h^-1 Mpc in the plane: 6.7e14 Msun/h within ~1.7 h^-1 Mpc (found on the 2048 tier)
PAIR = (-47.0, 28.5)                      # the centre of the third zoom: between it and its 5.3e14 neighbour at (-53.5, 18.8)
ZOOMS = [((0.0, 0.0), 500.0), ((0.0, 0.0), 125.0), ((0.0, 0.0), 50.0), ((0.0, 0.0), 12.5)]      # concentric: the 1024 / 2048 / 4096 tiers, then the core
NORM = LogNorm(vmin=0.2, vmax=20.0)       # the visualisations' matter norm
TITLE = "Multi-scale Volume"
SUBTITLE = "Continuous transition from low to high resolution"
FIG_W = TWO
LEFT_IN = 0.06                            # room for the half "5" tick label at the axis' left end
TGAP_IN, ZGAP_IN = 0.12, 0.10             # square -> tower; between zooms (vertical)
LAB_GAP_IN, RLAB_IN = 0.06, 0.26          # zoom size labels: gap from the panel, their column's width
HEAD_IN = 0.46                            # title block above the square
CB_W_FRAC, CB_H_IN = 0.36, 0.07
LW_FRAME, LW_BOX, LW_TIER = 1.2, 0.6, 0.4
FS_TIER = 6.5                             # the resolution labels inside the dashed squares
FS_LAB, FS_SMALL = 13.5, 8

# ---- data: the four tiers' slabs -------------------------------------------------------------------------------------------
rec = json.load(open(ONION / "onion_record.json"))
T = rec["tiers"]
RS = [t["r_science"] for t in T]                                    # 5000, 1500, 500, 125, 50 (the run's own)
SL = []
for t in T:
    # the root from the root-only re-run that evolved every tile to 6.42 h^-1 Gpc (the main run stopped at 5.1: empty corners), if present
    _src = ROOT64 if (t["tier"] == 0 and (ROOT64 / "tier0_slabs.npz").exists()) else ONION
    s = np.load(_src / f"tier{t['tier']}_slabs.npz")
    SL.append((np.log(np.maximum(s[PLANE].astype(np.float64), 1e-3)), float(s["dx"]), int(s["n"])))
THICK = float(np.load(ONION / "tier0_slabs.npz")["thick_mpc"])
print("[tiers]", [(t["n_per_gpc"], round(t["dx"], 3), t["r_science"]) for t in T], f"slab {THICK:.1f} h^-1 Mpc")
for t in T:                                                          # absolute checks of what is drawn (lightcone matter per shell)
    rr = t["radial"]
    print(f"[absolute] {t['n_per_gpc']} per Gpc/h: sigma(delta) {min(rr['sigma']):.2f}-{max(rr['sigma']):.2f}, max delta {max(rr['max']):.0f}")


def composite(centre, half, npix):
    """rho / rho_bar on an npix^2 image of the square |u - centre| < half: each pixel from the finest tier whose science shell holds it
    (bilinear in log density at the pixel centre)."""
    u = centre[0] + ((np.arange(npix) + 0.5) / npix * 2 - 1) * half
    v = centre[1] + ((np.arange(npix) + 0.5) / npix * 2 - 1) * half
    U, V = np.meshgrid(u, v, indexing="ij")
    r = np.maximum(np.abs(U), np.abs(V))                                # square shells: |u|, |v| <= r_science (>= 125 h^-1 Mpc inside each tier box)
    out = np.full((npix, npix), np.nan)
    for i, (lg, dx, n) in enumerate(SL):
        lo = RS[i + 1] if i + 1 < len(SL) else -1.0
        m = (r <= RS[i]) & (r > lo)
        if not m.any():
            continue
        fu, fv = U[m] / dx + n / 2 - 0.5, V[m] / dx + n / 2 - 0.5     # fractional cell-centre coordinates
        out[m] = np.exp(bilinear(lg, fu, fv))
    return out


cosmo = Cosmology(QUIJOTE_FIDUCIAL)
chi = lambda z: float(cosmo.comoving_distance(np.array([1.0 / (1.0 + z)]))[0])

# ---- layout (inches): square of side W on the left, a tower of N zooms of side cw on the right, same total height
N = len(ZOOMS)
# W + TGAP + cw + LAB_GAP + RLAB = FIG_W - LEFT_IN, with W = N cw + (N - 1) ZGAP
cw = (FIG_W - LEFT_IN - TGAP_IN - LAB_GAP_IN - RLAB_IN - (N - 1) * ZGAP_IN) / (N + 1)
W = N * cw + (N - 1) * ZGAP_IN
X_T = LEFT_IN + W + TGAP_IN                                          # the tower's left edge
row_y = 0.62                                                          # room for the square's axis below it
top_y = row_y
FIG_H = top_y + W + HEAD_IN
DPI = plt.rcParams["savefig.dpi"]
fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white")
rect = lambda x, y, w, h: [x / FIG_W, y / FIG_H, w / FIG_W, h / FIG_H]


def box(a, centre, half, lw=LW_BOX):
    a.add_patch(mpatches.Rectangle((centre[0] - half, centre[1] - half), 2 * half, 2 * half, fill=False, ec=ON_IMAGE, lw=lw, zorder=5))


def decorate(a, cen, half, first_zoom):
    """every later zoom window (solid, however small) and every resolution transition (dashed square, labelled in its inside top-left
    corner when that corner is in the panel)"""
    for c_, h_ in ZOOMS[first_zoom:]:
        box(a, c_, h_)
    lo, hi = np.array(cen) - half, np.array(cen) + half
    for t_, r_ in zip(T[1:], RS[1:]):
        if np.all(lo >= -r_) and np.all(hi <= r_):
            continue                                                  # the panel lies wholly inside this square: no edge to draw
        a.add_patch(mpatches.Rectangle((-r_, -r_), 2 * r_, 2 * r_, fill=False, ec=ON_IMAGE, lw=LW_TIER, ls=(0, (4, 3)), zorder=4))
        if first_zoom == 0 and lo[0] <= -r_ <= hi[0] and lo[1] <= r_ <= hi[1]:
            # obstacles: the finer tiers' squares and the zoom windows inside this square (x0, y0, x1, y1)
            obst = [(-r2, -r2, r2, r2) for r2 in RS if r2 < r_] + \
                   [(c_[0] - h_, c_[1] - h_, c_[0] + h_, c_[1] + h_) for c_, h_ in ZOOMS[first_zoom:] if h_ < r_]
            corner_label(a, -r_, r_, 2 * r_, obst, t_["n_per_gpc"])


def corner_label(a, x0, y0, w_room, obst, n):
    """'{n} particles/(Gpc/h)' in the inside top-left corner (x0, y0) of a square of side w_room: the largest size of 6.5 .. 4 pt, on one
    line or two, whose box (plus a small pad) stays inside the square and clear of every obstacle rectangle; none if nothing fits"""
    rend = fig.canvas.get_renderer()
    u = abs(a.transData.transform((1.0, 0))[0] - a.transData.transform((0, 0))[0])      # display px per data unit
    pad = 0.018 * fig.dpi / u
    for fs in (FS_TIER, 6.0, 5.5, 5.0, 4.5, 4.0):
        for txt in (f"${n}$ particles/(Gpc$/h$)", f"${n}$ particles\nper Gpc$/h$"):
            t = a.text(x0 + pad, y0 - pad, txt, ha="left", va="top", fontsize=fs, color=ON_IMAGE, zorder=6, linespacing=1.1)
            bb = t.get_window_extent(rend)
            w, h = bb.width / u, bb.height / u
            L, R, B, Tp = x0, x0 + w + 2 * pad, y0 - h - 2 * pad, y0
            if R <= x0 + w_room and not any(R > ox0 and L < ox1 and Tp > oy0 and B < oy1 for ox0, oy0, ox1, oy1 in obst):
                print(f"[label] {n} at {fs} pt ({'two lines' if chr(10) in txt else 'one line'})")
                return
            t.remove()
    print(f"[label] {n}: no size fits")


# ---- left: the whole box ---------------------------------------------------------------------------------------------------
ax = fig.add_axes(rect(LEFT_IN, top_y, W, W))
rho = composite((0.0, 0.0), R_BOX, int(round(W * DPI)))
ax.imshow(np.clip(np.nan_to_num(rho, nan=1.0).T, NORM.vmin, None), origin="lower", extent=(-R_BOX, R_BOX, -R_BOX, R_BOX),
          cmap=DM_CMAP, norm=NORM, interpolation="nearest", rasterized=True)
th = np.linspace(0, 2 * np.pi, 1441)
ax.set_xlim(-R_BOX, R_BOX); ax.set_ylim(-R_BOX, R_BOX); ax.set_aspect("equal")
for s_ in ax.spines.values():
    s_.set_linewidth(0.8)
decorate(ax, (0.0, 0.0), R_BOX, 0)
corner_label(ax, -R_BOX, R_BOX, 2 * R_BOX, [(-RS[1], -RS[1], RS[1], RS[1])], T[0]["n_per_gpc"])
ax.set_xticks(np.arange(-5000, 5001, 1000))
ax.xaxis.set_minor_locator(matplotlib.ticker.MultipleLocator(500))
ax.tick_params(axis="x", which="both", direction="out", top=False, bottom=True)
ax.set_xticklabels([f"${abs(v) / 1000:g}$" for v in np.arange(-5000, 5001, 1000)])
ax.set_yticks([])
ax.tick_params(axis="y", which="both", left=False, right=False)
ax.set_xlabel(r"Comoving Distance from the Observer [Gpc/$h$]", fontsize=FS_LAB, labelpad=3)
print("[box] rho percentiles 1/50/99/99.9:", np.round(np.nanpercentile(rho, [1, 50, 99, 99.9]), 2))

# title block above the square: title and subtitle left, the shared colour bar right
ty = top_y + W + HEAD_IN
fig.text(LEFT_IN / FIG_W, (ty - 0.02) / FIG_H, TITLE, ha="left", va="top", fontsize=19, color=ON_PAGE)
fig.text(LEFT_IN / FIG_W, (ty - 0.33) / FIG_H, SUBTITLE, ha="left", va="top", fontsize=7.5, color=MUTED)       # small: in the header's spare room
# the colour bar (user 2026-11-25): as wide as two zoom panels + the gap to the main box, right-aligned with the zoom column; numbers on TOP;
# the numbers + bar block centred vertically between the panels' top and the title's top (equal gaps); its label rho / rho_bar right of
# the bar in the column of the zoom size labels (same x, same size)
CB_TICK_FS, CB_PAD_PT = 8, 2
cb_w = 2 * cw + TGAP_IN
_f = plt.figure(); _t = _f.text(0, 0, "0.25", fontsize=CB_TICK_FS); _f.canvas.draw()
_lab_h = _t.get_window_extent().height / _f.dpi; plt.close(_f)                       # the tick numbers' height (inches)
blk = CB_H_IN + CB_PAD_PT / 72 + _lab_h
cb_y = top_y + W + ((ty - 0.02) - (top_y + W) - blk) / 2                               # the bar's bottom: equal gaps below / above the block
cax = fig.add_axes(rect(X_T + cw - cb_w, cb_y, cb_w, CB_H_IN))
cb = fig.colorbar(matplotlib.cm.ScalarMappable(norm=NORM, cmap=DM_CMAP), cax=cax, orientation="horizontal", extend="both", extendfrac=0.04)
cb.set_ticks([0.2, 0.5, 1, 2, 5, 10, 20])
cb.set_ticklabels(["0.2", "0.5", "1", "2", "5", "10", "20"])
cb.minorticks_off()
cax.xaxis.set_ticks_position("top")
cax.tick_params(which="both", direction="in", bottom=False, top=True, labeltop=True, labelbottom=False, labelsize=CB_TICK_FS,
                length=2.5, pad=CB_PAD_PT)
cb.outline.set_linewidth(0.6)
fig.text((X_T + cw + LAB_GAP_IN) / FIG_W, (cb_y + CB_H_IN / 2) / FIG_H, r"$\rho / \bar\rho$", ha="left", va="center",
         fontsize=FS_LAB * 0.8, color=ON_PAGE)
cb.outline.set_joinstyle("round")

# ---- right: the zoom tower, largest at the top --------------------------------------------------------------------------
npz = int(round(cw * DPI))
for i, (cen, half) in enumerate(ZOOMS):
    y0 = top_y + W - (i + 1) * cw - i * ZGAP_IN
    a = fig.add_axes(rect(X_T, y0, cw, cw))
    rho = composite(cen, half, npz)
    a.imshow(np.clip(rho.T, NORM.vmin, None), origin="lower", extent=(cen[0] - half, cen[0] + half, cen[1] - half, cen[1] + half),
             cmap=DM_CMAP, norm=NORM, interpolation="nearest", rasterized=True)
    a.set_xlim(cen[0] - half, cen[0] + half); a.set_ylim(cen[1] - half, cen[1] + half)
    a.set_xticks([]); a.set_yticks([])
    a.tick_params(which="both", top=False, bottom=False, right=False, left=False)
    for s_ in a.spines.values():
        s_.set_linewidth(0.8)
    decorate(a, cen, half, i + 1)
    for t_, r_ in zip(T, RS):                                        # a zoom that is a tier's region: its resolution in its own corner
        if abs(half - r_) < 1e-6 and cen == (0.0, 0.0):
            nxt = [(c_[0] - h_, c_[1] - h_, c_[0] + h_, c_[1] + h_) for c_, h_ in ZOOMS[i + 1:]]
            corner_label(a, -r_, r_, 2 * r_, nxt, t_["n_per_gpc"])
    w_ = 2 * half
    fig.text((X_T + cw + LAB_GAP_IN) / FIG_W, (y0 + cw / 2) / FIG_H, f"${w_:.0f}$" + r" Mpc/$h$", rotation=-90, ha="left", va="center",
             fontsize=FS_LAB * 0.8, color=ON_PAGE)
    print(f"[zoom {i}] centre {cen}, width {w_:.1f} h^-1 Mpc, {npz} px ({w_ / npz:.3f} h^-1 Mpc per px); rho percentiles 1/50/99/99.9/max:",
          np.round(np.nanpercentile(rho, [1, 50, 99, 99.9, 100]), 2))

save(fig, "onion_zoom_multiscale")
