"""Lagrangian-ownership + margin-overlap-add assembly for the CENTER-OBSERVER 4x4x1 Gpc/h
lightcone -- a direct port of `lightcone_assemble_margin.py`'s own validated fix (deposit only
each chunk's own Lagrangian-owned core particles onto a shared, margin-padded mesh; combine
overlapping margins between neighbours by ADDING density contributions) onto the new center-
observer grid geometry (`lightcone_center_extract.py`). The assembly logic itself does not care
where the observer sits -- only the grid layout (N_CHUNKS_PER_AXIS, RES_SUB_CORE, DX) -- so this is
a near-literal copy with the import source and chunk-tag swapped.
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

from lightcone_center_extract import CACHE_DIR, N_CHUNKS_PER_AXIS, RES_SUB_CORE, DX
from lightcone_run_chunk_buffered import BOXSIZE_CHUNK

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results"

MARGIN_CELLS = 8
OVERSAMPLE = 2
WORDER = 4
# Thin slice through the OBSERVER'S OWN z-height (500 Mpc/h, dead center of the single iz=0 layer)
# -- unlike the corner-observer build's z=[0,40] (near a chunk FACE), this sits deep in every
# chunk's own core, far from any buffer/core transition, and needs NO isochrone z-projection
# correction (Z_MID_rel=0 by construction).
SLICE_Z_LO, SLICE_Z_HI = 480.0, 520.0
N_PX_TOTAL = N_CHUNKS_PER_AXIS * RES_SUB_CORE * OVERSAMPLE


def owns_core_mask(res_local, buf_cells):
    n = res_local
    idx = onp.arange(n ** 3)
    ix_idx = idx // (n * n)
    iy_idx = (idx // n) % n
    iz_idx = idx % n
    lo, hi = buf_cells, buf_cells + RES_SUB_CORE
    return ((ix_idx >= lo) & (ix_idx < hi) & (iy_idx >= lo) & (iy_idx < hi)
            & (iz_idx >= lo) & (iz_idx < hi))


CHUNK_TAG = "center"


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
    dx_dyn = DX
    margin_mpc = margin_cells * dx_dyn
    res_core_render = RES_SUB_CORE * oversample
    margin_cells_render = margin_cells * oversample
    res_padded = res_core_render + 2 * margin_cells_render
    dx_render = dx_dyn / oversample
    boxsize_padded = res_padded * dx_render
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
                 f"y range [{pos_local[:,1].min():.2f},{pos_local[:,1].max():.2f}]", flush=True)

    assert onp.all(count >= 1), "some global pixel received no chunk contribution at all"
    combined = sum_delta + (count - 1)

    m = margin_cells * oversample
    combined = combined[m:-m, m:-m]

    combined_smooth = ndimage.gaussian_filter(combined, sigma=smooth_sigma, mode="nearest")
    return combined_smooth, combined


if __name__ == "__main__":
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    combined_smooth, combined_raw = assemble_margin()
    onp.savez_compressed(RESULTS_DIR / "lightcone_center_4x4_density_margin.npz",
                        delta=combined_smooth.astype(onp.float32))
    print(f"combined stats: min={combined_smooth.min():.3f} max={combined_smooth.max():.3f} "
         f"mean={combined_smooth.mean():.5f}, shape={combined_smooth.shape}", flush=True)
    print("DONE", flush=True)
