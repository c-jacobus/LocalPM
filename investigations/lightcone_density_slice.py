"""Smooth density-FIELD rendering for the 5x5x1 Gpc/h lightcone, replacing raw particle scatter --
per explicit user request, after confirming the particle-scatter figure's own visible "wrinkled
Lagrangian grid" at high-z/far chunks is real physics (distant material genuinely less collapsed
at its own earlier crossing epoch), not a bug.

**Correction, same session: an earlier version of this file used DISCO-DJ's own FFT-based
"phase-sheet" density estimator (`compute_field_quantity_from_particles(..., n_resample>1)`,
Fourier-interpolating the displacement field). Per direct user objection: this project's entire
point is avoiding global/FFT-based operations specifically BECAUSE they don't tile -- reusing one
in a post-processing renderer reintroduces exactly the class of problem the project's own
"CIC deposition only, never NUFFT" non-negotiable exists to avoid, even though it never touched
the actual dynamics. Replaced entirely with a strictly LOCAL pipeline: this project's own
already-validated `discodj.core.scatter_and_gather.scatter` (CIC/PCS mass assignment, no FFT) at a
modest oversample, followed by a real-space local Gaussian smoothing kernel (compact support, a
few cells -- the same class of operation as this project's own local Laplacian stencil,
`hyppm.operators.apply_laplacian`) to suppress raw-scatter shot noise. No FFT anywhere in this
file. (While investigating, DISCO-DJ's own `spawn_interpolated_particles(..., linear=True)` --
the one function that WOULD have offered genuinely local phase-sheet reconstruction -- was found
to be dead/untested code: it is never called by any of DISCO-DJ's own callers, fails even the
trivial zero-shift identity check, and its own `interpolate_field` "linear" branch hardcodes
`get_lagrangian_grid_vectors(..., boxsize=1.0)` while the surrounding shift math uses the REAL
boxsize -- a real dimensional mismatch, not something to build on. Not pursued further; the
plain-scatter-plus-local-smoothing approach below sidesteps needing it at all.)

**A second, independent finding from the same investigation, also a correction:** the bright,
coherent "ringing" line originally suspected to be a Fourier/Gibbs artifact from treating the
local (buffer+core) mesh as periodic is NOT a rendering artifact at all -- confirmed decisively by
reproducing the identical feature with PLAIN CIC/PCS scatter (no FFT, no phase-sheet resampling,
no interpolation of any kind) at the exact same location. It is a REAL density feature sitting
near the local mesh's own outer (buffer) edge, consistent with this project's own already-
documented "missing-particle" mechanism (RESULTS.md, twenty-fifth session): real particle
outflow near a chunk's own boundary with nothing replacing it. This location is normally never
rendered (the particle-scatter figure and the dynamics' own core-crop both stay safely inside the
buffer), so this specific edge signature was never visualized before this investigation went
looking for it. Local Gaussian smoothing does not remove it (confirmed directly -- smoothing only
blurs shot noise, not a genuine density feature), so the fix is the same GUARD_MPC extra-margin
trim used before, just correctly attributed: it avoids rendering too close to a REAL dynamical
edge effect, not a Fourier-interpolation artifact.

Requires the FULL, unmasked local position array per chunk (`pos_full`, already saved by
`lightcone_run_chunk_buffered.py` for the abandoned phase-sheet path) -- not strictly necessary for
plain scatter (which works on any particle subset), but kept as the input for consistency and
because it costs nothing extra to use the array already on disk.
"""
import sys
import time
from pathlib import Path

import numpy as onp
from scipy import ndimage
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from lightcone_extract import CACHE_DIR
from lightcone_run_chunk_buffered import BOXSIZE_CHUNK

SLICE_Z_LO, SLICE_Z_HI = 0.0, 40.0  # matches lightcone_figure.py's own particle-scatter slice
WORDER = 4               # PCS -- wider compact support than CIC, smoother raw deposit
NGRID_OUT_DEFAULT = 256  # output resolution across the FULL local (core+buffer) box
SMOOTH_SIGMA = 1.0       # local (real-space) Gaussian smoothing, in OUTPUT-grid cells -- purely
                        # to suppress raw-PCS-scatter shot noise; NOT masking the real edge
                        # feature below, which persists at any smoothing level (verified directly)
GUARD_MPC = 100.0        # extra trim beyond the dynamics buffer, avoiding the REAL density
                        # feature confirmed near the local mesh's own outer edge (see module
                        # docstring) -- a separate margin from the (already-validated, unchanged)
                        # 100 Mpc/h dynamics buffer itself; no N-body rerun needed for this fix.


def compute_chunk_density_slice(ix, iy, iz=0, ngrid_out=NGRID_OUT_DEFAULT, worder=WORDER,
                                smooth_sigma=SMOOTH_SIGMA, guard_mpc=GUARD_MPC, force=False):
    """Returns (delta_core_2d, meta) -- delta_core_2d is the chunk's own CORE-cropped, smoothed 2D
    density contrast in the [SLICE_Z_LO,SLICE_Z_HI] slab, resized to the nominal per-chunk pixel
    count (see module docstring re: the GUARD_MPC trim + resize)."""
    cache_path = CACHE_DIR / f"chunk_{ix}_{iy}_density_slice.npz"
    if cache_path.exists() and not force:
        with onp.load(cache_path) as d:
            return d["delta_core_2d"], {k: d[k] for k in d.files if k != "delta_core_2d"}

    t0 = time.time()
    chunk_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_buffered.npz"
    with onp.load(chunk_path) as d:
        pos_full = onp.asarray(d["pos_full"], dtype=onp.float64)
        global_offset = onp.asarray(d["global_offset"])
        boxsize_local = float(d["boxsize_local"])
        buf_cells = int(d["buf_cells"])
        res_local = int(d["res_local"])
    n_part_local = pos_full.shape[0]
    dx_local = boxsize_local / res_local

    mesh0 = jnp.zeros((ngrid_out,) * 3, dtype=jnp.float64)
    delta_3d = scatter(mesh0, jnp.asarray(pos_full), n_part_local, ngrid_out, boxsize_local,
                      dtype_num=64, worder=worder)

    z_local_lo = SLICE_Z_LO - global_offset[2]
    z_local_hi = SLICE_Z_HI - global_offset[2]
    iz0 = int(round(z_local_lo / boxsize_local * ngrid_out))
    iz1 = max(iz0 + 1, int(onp.ceil(z_local_hi / boxsize_local * ngrid_out)))
    iz0, iz1 = max(0, iz0), min(ngrid_out, iz1)

    delta_2d = onp.asarray(jnp.mean(delta_3d[:, :, iz0:iz1], axis=2))
    delta_2d_smooth = ndimage.gaussian_filter(delta_2d, sigma=smooth_sigma, mode="wrap")

    buf_mpc = buf_cells * dx_local  # actual dynamics buffer width (Mpc/h)
    core_lo_local = buf_mpc + guard_mpc
    core_hi_local = buf_mpc + BOXSIZE_CHUNK - guard_mpc
    px_lo = int(round(core_lo_local / boxsize_local * ngrid_out))
    px_hi = int(round(core_hi_local / boxsize_local * ngrid_out))
    delta_core_trimmed = delta_2d_smooth[px_lo:px_hi, px_lo:px_hi]

    n_px_nominal = int(round(BOXSIZE_CHUNK / boxsize_local * ngrid_out))
    zoom_factor = n_px_nominal / delta_core_trimmed.shape[0]
    delta_core_2d = ndimage.zoom(delta_core_trimmed, zoom_factor, order=1)

    meta = dict(ix=ix, iy=iy, iz=iz, ngrid_out=ngrid_out, worder=worder,
               smooth_sigma=smooth_sigma, guard_mpc=guard_mpc,
               n_core_px_trimmed=delta_core_trimmed.shape[0], n_core_px=delta_core_2d.shape[0],
               wall_time_s=time.time() - t0)
    onp.savez_compressed(cache_path, delta_core_2d=delta_core_2d.astype(onp.float32), **meta)
    print(f"chunk ({ix},{iy}): density slice done in {time.time()-t0:.1f}s, "
         f"n_core_px={delta_core_2d.shape[0]}, mean(delta)={delta_core_2d.mean():.4f}")
    return delta_core_2d, meta


if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    ngrid_out = int(sys.argv[3]) if len(sys.argv) > 3 else NGRID_OUT_DEFAULT
    delta_core_2d, meta = compute_chunk_density_slice(ix, iy, ngrid_out=ngrid_out, force=True)
    print(meta)
    print("DONE")
