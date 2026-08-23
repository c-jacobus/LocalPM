"""SMOOTHED_LPT_MESH.md sec 4.5 follow-up (per LPT_MESH_RESULTS.md's own recommended next step):
the buffer-prize-without-mesh test at a SINGLE isolated chunk was inconclusive by construction (a
lone Lagrangian-owned chunk structurally cannot recover mass only a NEIGHBOR's own ownership would
supply). This is the real, multi-chunk test: reuses `multi_chunk_tiling.py`'s own already-validated
2x2x2 (8-chunk) dynamics infrastructure UNMODIFIED (`chunk_bounds`, `run_open_buffered_subbox_
general`), but assembles via LAGRANGIAN ownership (mask each chunk's own particles by their
STARTING local grid index, before any dynamics; deposit only the owned subset at its TRUE final
GLOBAL position) instead of the existing EULERIAN-crop assembly `multi_chunk_assembly_forward.py`
already validated.

Simpler than the lightcone pipeline's own margin/overlap-add scheme: since every one of the
RES_SUPER^3 total particles is owned by EXACTLY ONE of the 8 chunks (Lagrangian ownership
partitions q-space into disjoint octants covering the whole domain), depositing each chunk's own
owned particles directly onto ONE SHARED, already-periodic super-box-sized mesh (accumulating via
`scatter`'s own `lax.scatter_add`, no margin/overlap bookkeeping needed at all) gives, after all 8
chunks, the density of the ENTIRE assembled super-box with no double-counting and no gaps by
construction -- provided the mask+global-shift logic is right (reuses the same construction
`buffer_lagrangian_ownership_test.py` already validated for one chunk).

Tests BOTH the established b=100 baseline (direct comparison to the existing Eulerian-assembly
numbers) and a narrower b=50 (the buffer-reduction question sec 4.5 was actually about).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics
from multi_chunk_tiling import chunk_bounds, run_open_buffered_subbox_general, N_CHUNKS_PER_AXIS

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_SCIENCE_MAX = 0.1


def lagrangian_core_mask(res_c, buf_cells, res_sub_core):
    """Same construction as buffer_lagrangian_ownership_test.py's own function -- True for the
    flattened index range corresponding to the nominal (unbuffered) core on all 3 axes."""
    idx = onp.arange(res_c)
    in_core_1d = (idx >= buf_cells) & (idx < buf_cells + res_sub_core)
    mask_3d = in_core_1d[:, None, None] & in_core_1d[None, :, None] & in_core_1d[None, None, :]
    return mask_3d.ravel()


def run_one_config(buf_mpc, cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, delta_mono):
    buf_cells = int(round(buf_mpc / bwt.DX))
    RS = bwt.RES_SUPER
    raw_count = jnp.zeros((RS, RS, RS), dtype=jnp.float64)
    n_owned_total = 0
    t0 = time.time()
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(ix, iy, iz)
                tC = time.time()
                pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general(
                    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                    lo_x - buf_cells, hi_x + buf_cells, lo_y - buf_cells, hi_y + buf_cells,
                    lo_z - buf_cells, hi_z + buf_cells)
                mask = lagrangian_core_mask(res_c, buf_cells, bwt.RES_SUB_CORE)
                assert int(mask.sum()) == bwt.RES_SUB_CORE ** 3
                pos_owned_local = pos_c[jnp.asarray(mask)]
                origin = jnp.asarray([(lo_x - buf_cells) * bwt.DX, (lo_y - buf_cells) * bwt.DX,
                                     (lo_z - buf_cells) * bwt.DX])
                pos_owned_global = jnp.mod(pos_owned_local + origin, bwt.BOXSIZE_SUPER)
                n_owned = bwt.RES_SUB_CORE ** 3
                raw_count = scatter(raw_count, pos_owned_global, n_owned, RS, bwt.BOXSIZE_SUPER,
                                   dtype_num=64, weight=jnp.ones((n_owned, 1)), worder=2)
                n_owned_total += n_owned
                print(f"    chunk ({ix},{iy},{iz}) buf={buf_mpc}: {time.time()-tC:.1f}s", flush=True)
    assert n_owned_total == RS ** 3, f"{n_owned_total} != {RS**3}"
    delta_lagrangian = onp.asarray(raw_count) - 1.0

    rel_rms = float(onp.linalg.norm(delta_lagrangian - delta_mono) / onp.linalg.norm(delta_mono))
    rows = kbinned_diagnostics(delta_lagrangian, delta_mono, bwt.BOXSIZE_SUPER, bwt.RES_SUPER,
                              K_SCIENCE_MAX, 100.0, n_bins=16)
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"  buf={buf_mpc} Mpc/h ({buf_cells} cells): rel_rms={rel_rms:.4f}  "
         f"max(1-r) k<0.1={max_1mr:.5f}  max|amp_ratio-1| k<0.1={max_ampdev:.5f}  "
         f"total {time.time()-t0:.1f}s", flush=True)
    return dict(buf_mpc=buf_mpc, buf_cells=buf_cells, rel_rms=rel_rms, rows=rows,
               max_1mr=max_1mr, max_ampdev=max_ampdev)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    print("=== monolithic reference ===", flush=True)
    t0 = time.time()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_mono = onp.asarray(scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER,
                                     bwt.BOXSIZE_SUPER, dtype_num=64, worder=2))
    print(f"  {time.time()-t0:.1f}s", flush=True)

    out = {}
    for buf_mpc in [100.0, 50.0]:
        print(f"\n=== Lagrangian-ownership 8-chunk assembly, buf={buf_mpc} Mpc/h ===", flush=True)
        out[str(buf_mpc)] = run_one_config(buf_mpc, cosmo, q_grid, grad_phi_ini_grid,
                                          grad_inv_mu2_grid, delta_mono)

    with open(RESULTS_DIR / "multi_chunk_lagrangian_assembly.json", "w") as f:
        json.dump(out, f, indent=2)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
