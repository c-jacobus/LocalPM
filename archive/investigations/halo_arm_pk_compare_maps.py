"""Halo map figure, per direct request: reproduce ~/KALEIDO/Halo-Maps.ipynb's own "Stacked_z0_
eulerian_halos" plot template (full-region + zoomed-in panels, halo particles colored by their own
average XY bulk-displacement direction via cmocean.phase, field particles black/translucent, PRD-
style serif figure) -- 3-way: Quijote's own real N-body truth, this project's own plain CIC
BASELINE model, and its current best model (A3, f=0.25/eps_soft=0.3) -- instead of KALEIDO's own
ZA/LNCA/N-body triple.

Reuses this project's own ALREADY-CACHED, ALREADY-VALIDATED FoF catalogs (`collapse_roc.py`, same
b=0.2 linking length KALEIDO itself uses) for ALL THREE fields -- no new FoF build needed, unlike
the notebook's own `fof_clusters_grid_periodic` (a different GPU FoF implementation neither
available nor needed here, since the full-box catalogs already exist).
"""
from pathlib import Path

import numpy as onp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as patches
from matplotlib.patches import ConnectionPatch

try:
    import cmocean
    cmap_ph = cmocean.cm.phase
except ImportError:
    cmap_ph = plt.get_cmap("twilight")

from collapse_roc import BOXSIZE, RES, N_MIN_LIST, M_MIN_LIST
from mu_calibration_test import QUIJOTE_DIR, CACHE_DIR

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# ── KALEIDO's own Halo-Maps.ipynb rcParams block, verbatim ──────────────────────
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "DejaVu Serif"],
    "font.size": 14,
    "axes.labelsize": 16,
    "axes.titlesize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.top": True,
    "ytick.right": True,
    "axes.edgecolor": "black",
    "axes.linewidth": 1.2,
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
})
FACE_COLOR = "white"
LINE_COLOR = "black"
ZOOM_COLOR = "black"

REGION_SIZE = 200.0
ZOOM_SIZE = 15.0  # smaller than the massive-cluster version's 50 -- a M~1-3e13 halo (N~15-45
                 # particles) is only ~1-2 Mpc/h across; a 50 Mpc/h zoom window would leave it a
                 # speck. Per M_MIN_LIST[0]/M_P's own R_200/dx_mesh table (Session 2 critique):
                 # R_200~0.5-0.8 dx_mesh~0.5-0.8 Mpc/h for this mass range.
SLICE_THICKNESS = 16.0
SEARCH_SLAB = 100.0
MIN_HALO_PARTICLES = N_MIN_LIST[0]  # matches this project's own M_min=1e13 convention
TARGET_N_LO, TARGET_N_HI = N_MIN_LIST[0], N_MIN_LIST[1]  # M~1e13 to 3e13 Msun/h -- the mass bin
                                                        # where A3's own correction gives its
                                                        # FULLEST benefit (mass-stratified mu test)

DX = BOXSIZE / RES


def build_q_grid():
    idx = onp.arange(RES) * DX
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    return qx.astype(onp.float32), qy.astype(onp.float32), qz.astype(onp.float32)


def _centrally_located_mask(cx, cy, cz):
    lo, hi = BOXSIZE / 4.0, 3.0 * BOXSIZE / 4.0
    z_ctr = BOXSIZE / 2.0
    return ((cx >= lo) & (cx < hi) & (cy >= lo) & (cy < hi) &
            (cz >= z_ctr - SEARCH_SLAB / 2.0) & (cz < z_ctr + SEARCH_SLAB / 2.0))


def find_massive_halo_centre(group_id, x, y, z):
    """Most massive halo whose centroid falls in the central search region (avoids picking one
    that straddles a periodic-wrap edge for the display window), matching the notebook's own
    convention."""
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    sum_x = onp.bincount(group_id, weights=x, minlength=n_groups)
    sum_y = onp.bincount(group_id, weights=y, minlength=n_groups)
    sum_z = onp.bincount(group_id, weights=z, minlength=n_groups)
    cx, cy, cz = sum_x / counts, sum_y / counts, sum_z / counts

    in_region = _centrally_located_mask(cx, cy, cz)
    candidate_sizes = onp.where(in_region, counts, -1)
    best = int(onp.argmax(candidate_sizes))
    return float(cx[best]), float(cy[best]), float(cz[best]), int(counts[best])


def find_halo_in_mass_bin_centre(group_id, x, y, z, n_lo, n_hi):
    """Largest centrally-located halo with particle count in [n_lo, n_hi) -- e.g. n_lo/n_hi set
    from M_MIN_LIST to target the M~1e13-3e13 Msun/h bin, the mass range where the mass-stratified
    mu-calibration test found A3's own correction gives its FULLEST benefit (closes the gap-to-
    ceiling almost completely), unlike the M>1e15 cluster the first version of this figure used
    (where A3 gives almost no improvement over baseline -- exactly why that figure showed little
    visual difference)."""
    n_groups = int(group_id.max()) + 1
    counts = onp.bincount(group_id, minlength=n_groups)
    sum_x = onp.bincount(group_id, weights=x, minlength=n_groups)
    sum_y = onp.bincount(group_id, weights=y, minlength=n_groups)
    sum_z = onp.bincount(group_id, weights=z, minlength=n_groups)
    cx, cy, cz = sum_x / counts, sum_y / counts, sum_z / counts

    in_region = _centrally_located_mask(cx, cy, cz)
    in_bin = (counts >= n_lo) & (counts < n_hi)
    candidate_sizes = onp.where(in_region & in_bin, counts, -1)
    best = int(onp.argmax(candidate_sizes))
    return float(cx[best]), float(cy[best]), float(cz[best]), int(counts[best])


def slice_halo_rgba(x, y, z, qx, qy, group_id, sizes_by_group, x0, x1, y0, y1, z_mid):
    sel = ((x >= x0) & (x < x1) & (y >= y0) & (y < y1) &
          (z >= z_mid - SLICE_THICKNESS / 2.0) & (z <= z_mid + SLICE_THICKNESS / 2.0))
    sx, sy, sg = x[sel], y[sel], group_id[sel]
    sqx, sqy = qx[sel], qy[sel]

    rgba = onp.zeros((len(sx), 4), dtype=onp.float32)
    rgba[:, 3] = 0.5  # field particles: black, semi-transparent

    in_halo = sizes_by_group[sg] >= MIN_HALO_PARTICLES
    if in_halo.any():
        angle_norm = plt.Normalize(-onp.pi, onp.pi)
        for hid in onp.unique(sg[in_halo]):
            hmask = (sg == hid) & in_halo
            avg_dx = (sx[hmask] - sqx[hmask]).mean()
            avg_dy = (sy[hmask] - sqy[hmask]).mean()
            theta = onp.arctan2(avg_dy, avg_dx)
            color = cmap_ph(angle_norm(theta))
            rgba[hmask] = onp.array(color, dtype=onp.float32)
            rgba[hmask, 3] = 0.95
    return sx, sy, rgba


def main():
    print("Loading positions + FoF catalogs...", flush=True)
    q_flat = onp.load(CACHE_DIR / "q_flat_512.npy").astype(onp.float32)
    qx_flat, qy_flat = q_flat[:, 0], q_flat[:, 1]

    disp_true = onp.load(QUIJOTE_DIR / "disp_z0.0.npy").astype(onp.float32).reshape(-1, 3)
    true_pos = (q_flat + disp_true) % BOXSIZE
    del disp_true
    true_group = onp.load(CACHE_DIR / "fof_group_id_quijote_true_res512_blink0.2.npy")

    baseline_pos = onp.load(CACHE_DIR / "model_pos_respm1024.npy").astype(
        onp.float32) % onp.float32(BOXSIZE)
    baseline_group = onp.load(CACHE_DIR / "fof_group_id_baseline_res512_blink0.2.npy")

    model_pos = onp.load(CACHE_DIR / "a3_pos_respm1024_w3_f0.25_K1_eps0.3.npy").astype(
        onp.float32) % onp.float32(BOXSIZE)
    model_group = onp.load(CACHE_DIR / "fof_group_id_a3_f025_eps03_res512_blink0.2.npy")

    fields = [
        (r"Quijote N-Body Truth", true_pos, true_group),
        (r"Baseline (CIC)", baseline_pos, baseline_group),
        (r"Ours (A3, $f{=}0.25$)", model_pos, model_group),
    ]
    sizes_by_field = [onp.bincount(g, minlength=int(g.max()) + 1) for _, _, g in fields]

    print(f"Locating a low-mass (M~1e13-3e13 Msun/h, N_part in [{TARGET_N_LO},{TARGET_N_HI})) "
         f"centrally-located halo in Quijote's own truth...", flush=True)
    hx, hy, hz, hsize = find_halo_in_mass_bin_centre(
        true_group, true_pos[:, 0], true_pos[:, 1], true_pos[:, 2], TARGET_N_LO, TARGET_N_HI)
    print(f"  centre=({hx:.1f},{hy:.1f},{hz:.1f}) Mpc/h, N_part={hsize} "
         f"(M~{hsize * 6.6e11:.2e} Msun/h)", flush=True)

    x_lo, x_hi = hx - REGION_SIZE / 2.0, hx + REGION_SIZE / 2.0
    y_lo, y_hi = hy - REGION_SIZE / 2.0, hy + REGION_SIZE / 2.0
    zx_lo, zx_hi = hx - ZOOM_SIZE / 2.0, hx + ZOOM_SIZE / 2.0
    zy_lo, zy_hi = hy - ZOOM_SIZE / 2.0, hy + ZOOM_SIZE / 2.0

    print("Building display slices...", flush=True)
    titles = [label for label, _, _ in fields]
    full_data, zoom_data = [], []
    for (label, pos, group), sizes in zip(fields, sizes_by_field):
        full_data.append(slice_halo_rgba(pos[:, 0], pos[:, 1], pos[:, 2], qx_flat, qy_flat,
                                         group, sizes, x_lo, x_hi, y_lo, y_hi, hz))
        zoom_data.append(slice_halo_rgba(pos[:, 0], pos[:, 1], pos[:, 2], qx_flat, qy_flat,
                                         group, sizes, zx_lo, zx_hi, zy_lo, zy_hi, hz))

    print("Plotting...", flush=True)
    n_cols = len(fields)
    fig = plt.figure(figsize=(5.5 * n_cols, 10), dpi=200, facecolor=FACE_COLOR)
    gs_main = gridspec.GridSpec(
        2, n_cols, hspace=0.06, wspace=0.06, left=0.07, right=0.98, top=0.93, bottom=0.06,
    )

    tick_step = 50
    half_r = REGION_SIZE / 2.0
    tick_vals = [int(v) for v in onp.arange(-half_r, half_r + 1, tick_step)]
    xtick_pos = [hx + v for v in tick_vals]
    ytick_pos = [hy + v for v in tick_vals]

    ztick_step = 5
    half_z = ZOOM_SIZE / 2.0
    ztick_vals = [int(v) for v in onp.arange(-half_z, half_z + 1, ztick_step)]
    zxtick_pos = [hx + v for v in ztick_vals]
    zytick_pos = [hy + v for v in ztick_vals]

    for col in range(n_cols):
        ax_full = fig.add_subplot(gs_main[0, col])
        px, py, c = full_data[col]
        ax_full.scatter(px, py, s=1.2, c=c, edgecolors="none", rasterized=True)
        ax_full.set_title(titles[col], fontsize=18, pad=8, color=LINE_COLOR)
        ax_full.set_xlim(x_lo, x_hi)
        ax_full.set_ylim(y_lo, y_hi)
        ax_full.set_aspect("equal", adjustable="box")
        ax_full.set_xticks(xtick_pos)
        ax_full.set_xticklabels([])
        ax_full.tick_params(colors=LINE_COLOR, labelcolor=LINE_COLOR)
        for spine in ax_full.spines.values():
            spine.set_edgecolor(LINE_COLOR)
            spine.set_linewidth(1.5)
        ax_full.add_patch(patches.Rectangle(
            (zx_lo, zy_lo), ZOOM_SIZE, ZOOM_SIZE, linewidth=1.5, edgecolor=ZOOM_COLOR,
            facecolor="none", zorder=5,
        ))
        if col == 0:
            ax_full.set_yticks(ytick_pos)
            ax_full.set_yticklabels(tick_vals)
            ax_full.set_ylabel(r"Eulerian Position [Mpc/$h$]", fontsize=16, color=LINE_COLOR)
        else:
            ax_full.set_yticks(ytick_pos)
            ax_full.set_yticklabels([])

        ax_zoom = fig.add_subplot(gs_main[1, col])
        zpx, zpy, zc = zoom_data[col]
        ax_zoom.scatter(zpx, zpy, s=10.0, c=zc, edgecolors="none", rasterized=True)
        ax_zoom.set_xlim(zx_lo, zx_hi)
        ax_zoom.set_ylim(zy_lo, zy_hi)
        ax_zoom.set_aspect("equal", adjustable="box")
        ax_zoom.set_xticks(zxtick_pos)
        ax_zoom.set_xticklabels([])
        ax_zoom.tick_params(colors=LINE_COLOR, labelcolor=LINE_COLOR)
        for spine in ax_zoom.spines.values():
            spine.set_edgecolor(ZOOM_COLOR)
            spine.set_linewidth(1.5)
        if col == 0:
            ax_zoom.set_yticks(zytick_pos)
            ax_zoom.set_yticklabels(ztick_vals)
            ax_zoom.set_ylabel(r"[Mpc/$h$]", fontsize=16, color=LINE_COLOR)
        else:
            ax_zoom.set_yticks(zytick_pos)
            ax_zoom.set_yticklabels([])

        for (bx, by), (tx, ty) in [((zx_lo, zy_lo), (0.0, 1.0)), ((zx_hi, zy_lo), (1.0, 1.0))]:
            con = ConnectionPatch(
                xyA=(bx, by), coordsA=ax_full.transData, xyB=(tx, ty), coordsB=ax_zoom.transAxes,
                color=ZOOM_COLOR, linewidth=1.5, linestyle="--", zorder=4,
            )
            fig.add_artist(con)

    out_path = RESULTS_DIR / "halo_map_quijote_vs_baseline_vs_ours_lowmass"
    fig.savefig(f"{out_path}.png", bbox_inches="tight", facecolor=FACE_COLOR, dpi=200)
    fig.savefig(f"{out_path}.pdf", bbox_inches="tight", facecolor=FACE_COLOR)
    print(f"Saved {out_path}.{{png,pdf}}")
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
