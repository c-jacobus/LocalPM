"""Density-slice visualization for the RES_SUB_CORE=512 volume-limit investigation (single chunk,
N=1, observer's own corner chunk (0,0)). Reuses `lightcone_density_slice.py`'s own strictly-LOCAL
rendering approach (CIC/PCS scatter, no FFT, + a small real-space Gaussian smoothing kernel) --
same class of operation as this project's own local Laplacian stencil -- rather than reinventing
it. Renders at NATIVE resolution (ngrid_out=res_local=564, matching the actual dynamics mesh
1:1 -- no oversampling needed, since n_part_local/res_local^3 = 1.0 particle/cell, this project's
own established matched-scaling convention) instead of the 5x5x1 pipeline's own 256-pixel/chunk
convention (irrelevant here -- this is a single-chunk demo, not a tiled mosaic).
"""
import sys
import time

import numpy as onp
from scipy import ndimage
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from lightcone_extract_512 import CACHE_DIR

WORDER = 4
SMOOTH_SIGMA = 1.0
SLICE_Z_LO_GLOBAL, SLICE_Z_HI_GLOBAL = 480.0, 520.0   # a representative 40 Mpc/h slab near the
                                                      # core's own mid-plane (global coords)


def compute_512_density_slice(out_tag="res512_fp32_b50_noinflow", slice_z_lo=SLICE_Z_LO_GLOBAL,
                              slice_z_hi=SLICE_Z_HI_GLOBAL, worder=WORDER,
                              smooth_sigma=SMOOTH_SIGMA):
    chunk_path = CACHE_DIR / f"chunk_0_0_lightcone_{out_tag}.npz"
    with onp.load(chunk_path) as d:
        pos_full = onp.asarray(d["pos_full"], dtype=onp.float64)
        global_offset = onp.asarray(d["global_offset"])
        boxsize_local = float(d["boxsize_local"])
        buf_cells = int(d["buf_cells"])
        res_local = int(d["res_local"])
        buffer_mpc = float(d["buffer_mpc"])

    n_part_local = pos_full.shape[0]
    dx_local = boxsize_local / res_local
    ngrid_out = res_local
    print(f"n_part_local={n_part_local}, res_local={res_local}, boxsize_local={boxsize_local:.3f}, "
         f"buf_cells={buf_cells} (buffer={buffer_mpc} Mpc/h)")

    t0 = time.time()
    mesh0 = jnp.zeros((ngrid_out,) * 3, dtype=jnp.float64)
    delta_3d = scatter(mesh0, jnp.asarray(pos_full), n_part_local, ngrid_out, boxsize_local,
                      dtype_num=64, worder=worder, chunk_size=ngrid_out ** 2)
    print(f"  ... scatter done in {time.time()-t0:.1f}s")

    z_local_lo = slice_z_lo - global_offset[2]
    z_local_hi = slice_z_hi - global_offset[2]
    iz0 = int(round(z_local_lo / boxsize_local * ngrid_out))
    iz1 = max(iz0 + 1, int(onp.ceil(z_local_hi / boxsize_local * ngrid_out)))
    iz0, iz1 = max(0, iz0), min(ngrid_out, iz1)

    delta_2d = onp.asarray(jnp.mean(delta_3d[:, :, iz0:iz1], axis=2))
    delta_2d_smooth = ndimage.gaussian_filter(delta_2d, sigma=smooth_sigma, mode="wrap")

    # crop to the CORE only (exclude the buffer ring) using the GLOBAL frame, matching every other
    # chunk in this project's own convention: core spans global [0, 1000] on each axis
    core_lo_local = -global_offset[0]  # global x=0
    core_hi_local = core_lo_local + 1000.0
    px_lo = int(round(core_lo_local / boxsize_local * ngrid_out))
    px_hi = int(round(core_hi_local / boxsize_local * ngrid_out))
    delta_core_2d = delta_2d_smooth[px_lo:px_hi, px_lo:px_hi]

    meta = dict(res_local=res_local, ngrid_out=ngrid_out, worder=worder, smooth_sigma=smooth_sigma,
               buffer_mpc=buffer_mpc, slice_z_lo=slice_z_lo, slice_z_hi=slice_z_hi,
               n_core_px=delta_core_2d.shape[0], wall_time_s=time.time() - t0)
    print(f"density slice done in {time.time()-t0:.1f}s, n_core_px={delta_core_2d.shape[0]}, "
         f"mean(delta)={delta_core_2d.mean():.4f}, std={delta_core_2d.std():.4f}")
    return delta_core_2d, meta


if __name__ == "__main__":
    delta_core_2d, meta = compute_512_density_slice()
    out_path = CACHE_DIR / "density_slice_chunk_0_0.npz"
    onp.savez_compressed(out_path, delta_core_2d=delta_core_2d.astype(onp.float32), **meta)
    print(f"saved to {out_path}")
    print(meta)
    print("DONE")
