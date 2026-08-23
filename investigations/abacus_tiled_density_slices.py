"""Family of density-slice renders for the Abacus tiled/mosaic comparison.

FIXED per user critique, confirmed by a decisive diagnostic (`abacus_tiled_seam_diagnosis.py`,
Test C): the ORIGINAL version of this script scattered each chunk's own owned particles onto its
OWN LOCAL mesh (wrapping at ITS OWN boundary) and then stitched the resulting FIELDS together --
exactly the field-domain CIC-truncation-at-seam mechanism the critique described. A controlled
test (splitting one already-continuous, genuinely seam-free chunk in half and reassembling via
this same field-domain method) reproduced a severe, decisive artifact (max(1-r)=0.017, a >100%
relative deviation in the worst cell) purely from the assembly bookkeeping, confirming the
mechanism directly.

This version does PARTICLE-DOMAIN assembly instead -- exactly matching
`abacus_tiled_assemble_compare.py`'s own P(k) computation (already verified correct, exact
partition, no gaps/overlaps): concatenate ALL 8 chunks' owned particles (global, already-Lagrangian-
owned, correctly-final-position coordinates) into ONE array, scatter ONCE onto ONE shared global
mesh, and slice per-chunk panels OUT OF that same global field. There is no field seam by
construction -- CIC deposit spreads naturally across chunk boundaries since it never sees a
per-chunk crop at all.
"""
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter

from discodj.core.scatter_and_gather import scatter

from abacus_tiled_extract import N_CHUNKS_PER_AXIS, RES_SUB_CHUNK, DX, CACHE_DIR
from abacus_tiled_window_filter import filter_to_window

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/moving_mesh")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

OVERSAMPLE = 1  # was 2 -- OOM'd on a single global scatter of 134M particles onto a 1024^3 mesh;
                # oversample=1 (matching the P(k) script's own RES=512 mesh exactly) fits and is
                # still an apples-to-apples check against the P(k) analysis
SMOOTH_SIGMA = 1.0
SLAB_CELLS = 4  # thin z-slab (in owned-core cells) to average over for the 2D slice


def _load_owned(ix, iy, iz=0, suffix=""):
    path = CACHE_DIR / f"subchunk_{ix}_{iy}_{iz}{suffix}.npz"
    with onp.load(path) as d:
        pos_raw_final = onp.asarray(d["pos_raw_final"], dtype=onp.float64)
        buf_cells = int(d["buf_cells"])
        res_local = int(d["res_local"])
        res_sub_chunk = int(d["res_sub_chunk"])

    idx = onp.arange(res_local)
    owned_1d = (idx >= buf_cells) & (idx < buf_cells + res_sub_chunk)
    owned_3d = owned_1d[:, None, None] & owned_1d[None, :, None] & owned_1d[None, None, :]
    owned_flat = owned_3d.reshape(-1)
    return pos_raw_final[owned_flat]


def main(suffix=""):
    t0 = time.time()
    n = N_CHUNKS_PER_AXIS
    core_total = n * RES_SUB_CHUNK
    boxsize_total = core_total * DX
    ngrid_total = core_total * OVERSAMPLE

    print(f"=== particle-domain assembly: scattering each chunk's own owned particles onto ONE "
         f"shared, accumulating global mesh ===", flush=True)
    # A single scatter() call over all 134M particles at once OOMs -- not in the chunked deposit
    # loop itself (chunk_size handles that fine) but in scatter()'s own UNCHUNKED position-space
    # conversion preprocessing, which runs before any chunking takes effect (this project's own
    # already-documented finding: "chunk_size only reduces scatter/gather's own peak memory... the
    # failing allocation is gather()'s own unchunked position-conversion preprocessing"). Fixed by
    # accumulating per-chunk instead: scatter() WITHOUT an explicit `weight` returns density
    # CONTRAST using THAT CALL's OWN n_part_tot as the implied mean (a documented trap for
    # multi-call accumulation, abacus_density_reduction.py) -- passing an explicit `weight=1`
    # routes through the unnormalized "raw mass" path instead, which DOES accumulate correctly
    # across repeated calls (verified elsewhere in this project to ~1e-15).
    #
    # FIXED (per user report of "noticeable edge effects on the outer border"): DISCO-DJ's own
    # scatter() unconditionally wraps positions via np.mod(pos, boxsize) -- correct for a genuinely
    # periodic box, wrong here, since the tiled volume is a NON-PERIODIC open window and every one
    # of the 8 chunks touches its outer boundary. A particle that drifted slightly outside
    # [0, boxsize_total) at a true outer edge was being silently wrapped to the OPPOSITE face
    # instead of correctly dropped -- see abacus_tiled_window_filter.py for the full mechanism.
    mesh_mass = jnp.zeros((ngrid_total,) * 3, dtype=jnp.float64)
    n_part = 0
    n_dropped_total = 0
    n_total_owned = 0
    for ix in range(n):
        for iy in range(n):
            for iz in range(n):
                pos_chunk = _load_owned(ix, iy, iz, suffix=suffix)
                pos_kept, n_dropped, n_owned = filter_to_window(pos_chunk, boxsize_total)
                n_dropped_total += n_dropped
                n_total_owned += n_owned
                n_chunk = pos_kept.shape[0]
                n_part += n_chunk
                w = jnp.ones((n_chunk, 1), dtype=jnp.float64)
                mesh_mass = scatter(mesh_mass, jnp.asarray(pos_kept), n_chunk, ngrid_total,
                                   boxsize_total, dtype_num=64, worder=4, weight=w)
    print(f"... dropped {n_dropped_total}/{n_total_owned} owned particles that drifted outside "
         f"the [0,{boxsize_total:.0f})^3 window (open outer boundary, NOT wrapped) -- "
         f"{100*n_dropped_total/n_total_owned:.4f}%", flush=True)
    rho_bar = float(jnp.mean(mesh_mass))
    delta_3d_global = onp.asarray(mesh_mass / rho_bar - 1.0)
    print(f"... {n_part} particles assembled via per-chunk accumulation, worder=4, "
         f"oversample={OVERSAMPLE}, {time.time()-t0:.1f}s", flush=True)

    iz0 = ngrid_total // 2 - (SLAB_CELLS * OVERSAMPLE) // 2
    iz1 = iz0 + SLAB_CELLS * OVERSAMPLE
    delta_2d_global = delta_3d_global[:, :, iz0:iz1].mean(axis=2)
    delta_2d_global_smooth = gaussian_filter(delta_2d_global, sigma=SMOOTH_SIGMA, mode="wrap")
    onp.save(RESULTS_DIR / f"abacus_tiled_delta_slice{suffix}.npy", delta_2d_global_smooth)
    print(f"saved raw slice array to abacus_tiled_delta_slice{suffix}.npy", flush=True)

    # per-chunk panel view: just SLICE the relevant sub-region out of the SAME global field --
    # no separate scatter, no separate local mesh, no seam possible by construction.
    per_chunk_ngrid = RES_SUB_CHUNK * OVERSAMPLE
    fig, axes = plt.subplots(n, n, figsize=(4 * n, 4 * n), squeeze=False)
    for ix in range(n):
        for iy in range(n):
            gx0, gy0 = ix * per_chunk_ngrid, iy * per_chunk_ngrid
            panel = delta_2d_global_smooth[gx0:gx0 + per_chunk_ngrid, gy0:gy0 + per_chunk_ngrid]
            ax = axes[n - 1 - iy][ix]
            ax.imshow(onp.log10(1 + panel).T, origin="lower", cmap="inferno",
                     extent=[ix * RES_SUB_CHUNK * DX, (ix + 1) * RES_SUB_CHUNK * DX,
                            iy * RES_SUB_CHUNK * DX, (iy + 1) * RES_SUB_CHUNK * DX])
            ax.set_title(f"chunk ({ix},{iy}) [sliced from global field]", fontsize=10)
            if ix == 0:
                ax.set_ylabel("y [Mpc/h]")
            if iy == 0:
                ax.set_xlabel("x [Mpc/h]")
    fig.suptitle("Abacus-cosmology tiled mosaic: per-chunk density slices (PARTICLE-DOMAIN "
                "assembly -- fixed)\n"
                f"(log10(1+delta), z-slab of {SLAB_CELLS} owned-core cells, dx={DX:.4f} Mpc/h)",
                y=1.0)
    fig.tight_layout()
    per_chunk_path = RESULTS_DIR / "abacus_tiled_density_slices_family.png"
    fig.savefig(per_chunk_path, dpi=130, bbox_inches="tight")
    print(f"saved {per_chunk_path}", flush=True)

    fig2, ax2 = plt.subplots(figsize=(8, 8))
    ax2.imshow(onp.log10(1 + delta_2d_global_smooth).T, origin="lower", cmap="inferno",
              extent=[0, boxsize_total, 0, boxsize_total])
    for i in range(1, n):
        ax2.axvline(i * RES_SUB_CHUNK * DX, color="cyan", lw=0.5, alpha=0.5)
        ax2.axhline(i * RES_SUB_CHUNK * DX, color="cyan", lw=0.5, alpha=0.5)
    ax2.set_xlabel("x [Mpc/h]"); ax2.set_ylabel("y [Mpc/h]")
    ax2.set_title(f"Assembled {n}x{n} mosaic, Abacus cosmology, PARTICLE-DOMAIN assembly (fixed)\n"
                 f"(dx={DX:.4f} Mpc/h, cyan lines = chunk boundaries, shown for reference only "
                 f"-- no field seam exists at these positions by construction)")
    fig2.tight_layout()
    mosaic_path = RESULTS_DIR / "abacus_tiled_density_mosaic.png"
    fig2.savefig(mosaic_path, dpi=140, bbox_inches="tight")
    print(f"saved {mosaic_path}", flush=True)
    print(f"total wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
