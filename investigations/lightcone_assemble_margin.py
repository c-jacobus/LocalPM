"""Ports the 4x1x1 diagnostic's own margin-based Lagrangian-ownership assembly fix
(`lightcone4_assemble.py`'s `load_and_scatter_tiled_margin`) into the full 5x5x1 pipeline, per
direct user request ("this was fixed in the 4x1x1 so universalize that change").

The 4x1x1 fix and the CURRENT 5x5x1 canonical renderer (`lightcone_density_slice.py`) differ
structurally, not just in scale, so this is not a literal copy-paste:

- `lightcone_density_slice.py` deposits ALL of a chunk's own local particles (`pos_full`, core AND
  buffer, unfiltered) onto that chunk's OWN full local mesh, then trims GUARD_MPC=100 beyond the
  dynamics buffer and RESIZES (`ndimage.zoom`) the remaining ~800 Mpc/h window back up to the
  nominal 1000 Mpc/h tile size before tiling.
- That resize is the real, previously-uncaught mechanism behind the "very strong edge
  discontinuities" this session's user report flagged as WORSE in the 5x5x1 figure than the 4x1x1
  one: two neighbouring tiles each independently stretch a *different*, non-overlapping ~800 Mpc/h
  sub-window of their own local mesh to fill a 1000 Mpc/h frame, so the pixel pair that ends up
  touching at a shared tile edge are NOT the same physical locations either chunk actually shares
  with its neighbour -- a real spatial distortion, not a missing-particle gap, and structurally
  guaranteed to be worse than 4x1x1's small (~15-16 Mpc/h) wraparound-drift gap (issue #1), since
  the 5x5x1 renderer never had gapless/disjoint Lagrangian ownership OR a 1:1 (unstretched)
  core-to-tile mapping in the first place.

Fix, following the SAME two-part precedent already validated for issue #1: (1) deposit only each
chunk's own Lagrangian-OWNED particles (fixed by starting/Lagrangian grid index, computed here by
grid-index arithmetic on `pos_full`'s own saved ordering -- no rerun of the dynamics needed, since
`pos_full`/`crossed_full` are already saved unmasked and in the same grid order as the extraction);
(2) deposit onto a mesh padded by `MARGIN_CELLS` on every axis (not resized/stretched) and combine
overlapping margins between the 5x5 grid's neighbours by ADDING density contributions (the
`combined_delta = sum(delta_i) + (n_contributors - 1)` identity derived and verified in
`lightcone4_assemble.py`, generalizing unchanged to 2D corner regions touched by up to 4 chunks).
No GUARD_MPC trim, no zoom/resize -- every tile is exactly and only its own 1000 Mpc/h core,
1:1, so neighbouring tiles' shared edge pixels are the same physical location on both sides by
construction.
"""
import copy
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from scipy import ndimage
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from discodj.core.scatter_and_gather import scatter

from lightcone_extract import CACHE_DIR, N_CHUNKS_PER_AXIS, RES_SUB_CORE, DX
from lightcone_run_chunk_buffered import BOXSIZE_CHUNK

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "lightcone"

MARGIN_CELLS = 8       # in DYNAMICS cells (same rationale/margin as the 4x1x1 fix: comfortably >
                       # the documented ~15-16 Mpc/h max Lagrangian-ownership drift)
OVERSAMPLE = 2         # render resolution relative to the dynamics mesh -- matches
                       # lightcone_density_slice.py's own NGRID_OUT_DEFAULT=256 convention
                       # (256/RES_SUB_CORE=2) so this fix isn't ALSO over-smoothed relative to the
                       # canonical renderer purely from a coarser pixel grid.
WORDER = 4
SLICE_Z_LO, SLICE_Z_HI = 0.0, 40.0
N_PX_TOTAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * OVERSAMPLE


def owns_core_mask(res_local, buf_cells):
    """Static Lagrangian-ownership mask, computed by grid-INDEX arithmetic on pos_full's own saved
    C-order-flattened (res_local,res_local,res_local) grid -- equivalent to (and cheaper than)
    recomputing q_local's own values, since a chunk's Lagrangian grid is a fixed regular grid and
    `select_lightcone_shell` provably preserves per-particle ordering (indexes with plain
    `onp.arange(n_part)`, never gathers/sorts) -- verified directly against the value-based
    (q_local) mask on one chunk before trusting this for all 25."""
    n = res_local
    idx = onp.arange(n ** 3)
    ix_idx = idx // (n * n)
    iy_idx = (idx // n) % n
    iz_idx = idx % n
    lo, hi = buf_cells, buf_cells + RES_SUB_CORE
    return ((ix_idx >= lo) & (ix_idx < hi) & (iy_idx >= lo) & (iy_idx < hi)
            & (iz_idx >= lo) & (iz_idx < hi))


CHUNK_TAG = "fast"  # reads investigations/lightcone_run_chunk_fast.py's own output convention
                    # (chunk_{ix}_{iy}_lightcone_fast.npz) -- set to "buffered" to read the
                    # original (slower, pre-speed-fix) production cache instead.


def load_chunk_owned(ix, iy, tag=CHUNK_TAG):
    p = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_{tag}.npz"
    with onp.load(p) as d:
        pos_full = onp.asarray(d["pos_full"], dtype=onp.float64)
        crossed_full = onp.asarray(d["crossed_full"])
        buf_cells = int(d["buf_cells"])
        res_local = int(d["res_local"])
    owns = owns_core_mask(res_local, buf_cells)
    keep = owns & crossed_full
    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, 0.0])
    pos_local = pos_full[keep] - core_offset[None, :]
    return pos_local


def assemble_margin(margin_cells=MARGIN_CELLS, oversample=OVERSAMPLE, z_lo=SLICE_Z_LO,
                    z_hi=SLICE_Z_HI, smooth_sigma=1.0):
    # Render mesh is OVERSAMPLE x finer than the dynamics mesh; margin is specified in DYNAMICS
    # cells (comfortably > the documented drift in physical Mpc) and converted to the finer render
    # grid so the padded region's own PHYSICAL width is unchanged.
    dx_dyn = DX
    margin_mpc = margin_cells * dx_dyn
    res_core_render = RES_SUB_CORE * oversample
    margin_cells_render = margin_cells * oversample
    res_padded = res_core_render + 2 * margin_cells_render
    dx_render = dx_dyn / oversample
    boxsize_padded = res_padded * dx_render
    # n_part_tot for scatter()'s own rhomean=n_part_tot/res**dim must reproduce the TRUE physical
    # mean density (RES_SUB_CORE**3 real particles per BOXSIZE_CHUNK**3, the matched-scaling
    # convention), not res_padded**3 particles spread over the padded volume -- see module
    # docstring / lightcone4_assemble.py's own docstring for the normalization pitfall this avoids.
    n_part_tot_render = RES_SUB_CORE ** 3 * (boxsize_padded / BOXSIZE_CHUNK) ** 3
    iz0 = int(round((z_lo + margin_mpc) / boxsize_padded * res_padded))
    iz1 = max(iz0 + 1, int(onp.ceil((z_hi + margin_mpc) / boxsize_padded * res_padded)))

    sum_delta = onp.zeros((N_PX_TOTAL, N_PX_TOTAL), dtype=onp.float64)
    count = onp.zeros((N_PX_TOTAL, N_PX_TOTAL), dtype=onp.int32)

    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            pos_local = load_chunk_owned(ix, iy)
            pos_padded = pos_local + margin_mpc
            mesh_cube = jnp.zeros((res_padded,) * 3, dtype=jnp.float64)
            delta_cube = scatter(mesh_cube, jnp.asarray(pos_padded), n_part_tot_render, res_padded,
                                boxsize_padded, dtype_num=64, worder=WORDER)
            delta_cube = onp.asarray(delta_cube)
            delta_2d = delta_cube[:, :, iz0:iz1].mean(axis=2)

            gx_lo = ix * res_core_render - margin_cells_render
            gx_hi = ix * res_core_render + res_core_render + margin_cells_render
            gy_lo = iy * res_core_render - margin_cells_render
            gy_hi = iy * res_core_render + res_core_render + margin_cells_render
            sx_lo, sx_hi = 0, res_padded
            sy_lo, sy_hi = 0, res_padded
            if gx_lo < 0:
                sx_lo += -gx_lo; gx_lo = 0
            if gx_hi > N_PX_TOTAL:
                sx_hi -= (gx_hi - N_PX_TOTAL); gx_hi = N_PX_TOTAL
            if gy_lo < 0:
                sy_lo += -gy_lo; gy_lo = 0
            if gy_hi > N_PX_TOTAL:
                sy_hi -= (gy_hi - N_PX_TOTAL); gy_hi = N_PX_TOTAL

            sum_delta[gx_lo:gx_hi, gy_lo:gy_hi] += delta_2d[sx_lo:sx_hi, sy_lo:sy_hi]
            count[gx_lo:gx_hi, gy_lo:gy_hi] += 1
            print(f"chunk ({ix},{iy}): n_owned_crossed={pos_local.shape[0]}, "
                 f"local x range [{pos_local[:,0].min():.2f},{pos_local[:,0].max():.2f}], "
                 f"y range [{pos_local[:,1].min():.2f},{pos_local[:,1].max():.2f}]")

    assert onp.all(count >= 1), "some global pixel received no chunk contribution at all"
    combined = sum_delta + (count - 1)

    # Trim the OUTER margin band at the true domain edges (ix/iy in {0, N-1}'s own unpaired low/
    # high margin, which has no neighboring chunk to overlap-add with). Internal boundaries need
    # no such trim -- there, a real neighbor's own overflow fills the margin with genuine data.
    # At the domain's own outer edges there is no neighbor, so that band is mostly VACUUM beyond
    # the actual observed drift (margin_cells is sized with ~3x headroom over the documented
    # ~15-18 Mpc/h max drift, so most of a margin's own width is empty there) -- confirmed directly
    # by rendering one edge chunk's own padded deposit in isolation (blank until ~55 of a 62.5
    # Mpc/h margin). Left in, this shows up as a near-vacuum-to-real-data edge transition that the
    # LogNorm display renders as ringing/striping at all 4 outer edges of the assembled mosaic.
    m = margin_cells * oversample
    combined = combined[m:-m, m:-m]

    combined_smooth = ndimage.gaussian_filter(combined, sigma=smooth_sigma, mode="nearest")
    return combined_smooth, combined


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined_smooth, combined_raw = assemble_margin()
    onp.savez_compressed(RESULTS_DIR / "lightcone_5x5_density_margin.npz",
                        delta=combined_smooth.astype(onp.float32))
    print(f"combined stats: min={combined_smooth.min():.3f} max={combined_smooth.max():.3f} "
         f"mean={combined_smooth.mean():.5f}, shape={combined_smooth.shape}")

    cmap_grey = copy.copy(plt.get_cmap("gray_r"))
    cmap_grey.set_under("white"); cmap_grey.set_bad("white")
    dx_render = DX / OVERSAMPLE
    boxsize_total = combined_smooth.shape[0] * dx_render   # post-trim extent, not N_PX_TOTAL
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.imshow(combined_smooth.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10.0),
             cmap=cmap_grey, extent=[0, boxsize_total, 0, boxsize_total])
    ax.set_xlabel("global x [Mpc/h]"); ax.set_ylabel("global y [Mpc/h]")
    ax.set_title("5x5x1 lightcone, Lagrangian-ownership + margin assembly (universalized fix)")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "hyppm_lightcone_radial_5x5_gpc_margin.png", dpi=160)
    print(f"saved: {RESULTS_DIR / 'hyppm_lightcone_radial_5x5_gpc_margin.png'}")
    print("DONE")
