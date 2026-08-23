"""Per user critique on LPT_MESH_RESULTS.md sec 4: does the mesh buy anything the buffer-prize
does not already get from a bookkeeping change alone?

The 4.1x buffer overhead (CLAUDE.md, twenty-fifth session) comes from EULERIAN-position-based
chunk ownership: a particle counts as "core" only if its FINAL position lands in the nominal core
box, so the buffer must be wide enough that (a) buffer-born particles that drift IN are captured
and (b) core-born particles that drift OUT are still simulated accurately by a NEIGHBOR's own
buffer. Assigning ownership by LAGRANGIAN q-index instead (each chunk owns a FIXED particle set
forever, already validated for lightcone assembly -- CLAUDE.md's "Lagrangian ownership" fix)
removes reason (a)/(b) as buffer requirements entirely; the buffer then only needs to (i) keep a
core-owned particle's own excursion inside the simulated domain (~max|Psi|) and (ii) give the
FIELD accurate boundary information (~60 Mpc/h decay scale, already characterized). Predicted
buffer: ~19.4 (99th-pctile |Psi|, already measured in Phase 0) + ~60 ~= 80-100 Mpc/h, vs the
current 150.

Reuses `buffer_width_test.py`'s own dynamics UNMODIFIED (same super-box, same
`run_open_buffered_subbox`, same reference) -- only the OUTPUT crop changes: Eulerian (existing,
index-crop of the final density = equivalent to final-position masking) vs Lagrangian (new,
mask final positions by each particle's OWN starting local-grid index, before any dynamics).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from buffer_width_test import (build_super_box, run_reference_super, run_open_buffered_subbox,
                              RES_SUPER, BOXSIZE_SUPER, RES_SUB_CORE, BOXSIZE_SUB_CORE,
                              LO_CORE, HI_CORE, DX)
from lpt_mesh_phase1_gates import kbinned_1mr_Pratio

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BUFFER_LIST_MPC = [50.0, 75.0, 100.0, 150.0]  # brackets the predicted 80-100 Mpc/h crossover;
                                             # 150 kept for direct comparison to the established
                                             # Eulerian-ownership baseline (CLAUDE.md value: 0.00027)


def lagrangian_core_mask(res_c, buf_cells, res_sub_core):
    """Boolean mask, in the SAME flattened order q_local/x/pi use (extract_cube's own
    `[lo:hi,lo:hi,lo:hi,:].reshape(-1,3)`), True for particles whose LOCAL starting grid index
    (not final position) lies in the nominal core [buf_cells:buf_cells+res_sub_core) on all 3
    axes."""
    idx = onp.arange(res_c)
    in_core_1d = (idx >= buf_cells) & (idx < buf_cells + res_sub_core)
    mask_3d = in_core_1d[:, None, None] & in_core_1d[None, :, None] & in_core_1d[None, None, :]
    return mask_3d.ravel()


def main():
    t_setup0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box()
    print(f"setup: {time.time()-t_setup0:.1f}s", flush=True)

    t0 = time.time()
    pos_super, n_part_super = run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    print(f"(A) reference super-box run: {time.time()-t0:.1f}s", flush=True)
    mesh_super = jnp.zeros((RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, RES_SUPER, BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE])

    results = {}
    for b in BUFFER_LIST_MPC:
        buf_cells = int(round(b / DX))
        lo_cb = LO_CORE - buf_cells
        hi_cb = HI_CORE + buf_cells
        res_c = hi_cb - lo_cb
        print(f"\n--- buffer b={b} Mpc/h ({buf_cells} cells): core+buffer [{lo_cb}:{hi_cb})^3 ---", flush=True)
        t0 = time.time()
        pos_c, n_part_c, boxsize_c, res_c2 = run_open_buffered_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
        assert res_c2 == res_c
        print(f"(C) open+buffered run (b={b}): {time.time()-t0:.1f}s", flush=True)

        # (existing) Eulerian-ownership crop: deposit all core+buffer particles, then INDEX-crop
        # the density field -- equivalent to masking particles by FINAL position.
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_eulerian = delta_c_full[buf_cells:buf_cells + RES_SUB_CORE,
                                       buf_cells:buf_cells + RES_SUB_CORE,
                                       buf_cells:buf_cells + RES_SUB_CORE]

        # (new) Lagrangian-ownership crop: mask by STARTING local grid index (never touches the
        # dynamics), deposit ONLY those particles' final positions -- but onto the FULL
        # core+buffer-sized mesh (same frame pos_c already lives in), NOT a core-only-sized one.
        # Depositing onto a core-only mesh would let scatter's own internal mod-res wraparound
        # silently fold any real excursion beyond the nominal core onto the OPPOSITE face of that
        # tiny mesh -- exactly the Lagrangian-mosaic border-gap mechanism already diagnosed for
        # the lightcone pipeline (CLAUDE.md, "Diagnose Lagrangian mosaic border gaps"), not a
        # genuine ownership-scheme effect. The full core+buffer mesh is comfortably larger than
        # any realistic excursion (buffer >> 99th-pctile |Psi|~19.4 Mpc/h), so no false wrap here.
        # Explicit weight=ones gives the RAW (unnormalized) deposited count -- scatter's own
        # automatic contrast normalization assumes n_part_tot/res^dim particles per cell, which
        # would be wrong for a SUBSET deposited onto the full-size mesh; the matched-scaling
        # convention this project always uses means the correct expected count is exactly 1/cell
        # regardless, so `count - 1` is applied manually instead.
        mask = lagrangian_core_mask(res_c, buf_cells, RES_SUB_CORE)
        assert int(mask.sum()) == RES_SUB_CORE ** 3, f"mask count {mask.sum()} != {RES_SUB_CORE**3}"
        pos_core_lagrangian = pos_c[jnp.asarray(mask)]
        mesh_c2 = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        raw_count = onp.asarray(scatter(mesh_c2, pos_core_lagrangian, RES_SUB_CORE ** 3, res_c, boxsize_c,
                                       dtype_num=64, weight=jnp.ones((RES_SUB_CORE ** 3, 1)), worder=2))
        delta_full_lagrangian = raw_count - 1.0
        delta_c_lagrangian = delta_full_lagrangian[buf_cells:buf_cells + RES_SUB_CORE,
                                                   buf_cells:buf_cells + RES_SUB_CORE,
                                                   buf_cells:buf_cells + RES_SUB_CORE]

        rows_eulerian = kbinned_1mr_Pratio(delta_c_eulerian, delta_ref_core, BOXSIZE_SUB_CORE, n_bins=8, kmax=0.1)
        rows_lagrangian = kbinned_1mr_Pratio(delta_c_lagrangian, delta_ref_core, BOXSIZE_SUB_CORE, n_bins=8, kmax=0.1)
        max_1mr_eul = max(r["one_minus_r"] for r in rows_eulerian)
        max_Pdev_eul = max(abs(r["P_ratio"] - 1) for r in rows_eulerian)
        max_1mr_lag = max(r["one_minus_r"] for r in rows_lagrangian)
        max_Pdev_lag = max(abs(r["P_ratio"] - 1) for r in rows_lagrangian)
        print(f"b={b}: EULERIAN max(1-r) k<0.1={max_1mr_eul:.5f} max|P_ratio-1|={max_Pdev_eul:.5f}  |  "
             f"LAGRANGIAN max(1-r) k<0.1={max_1mr_lag:.5f} max|P_ratio-1|={max_Pdev_lag:.5f}", flush=True)

        results[str(b)] = dict(buffer_mpc=b, buf_cells=buf_cells,
                              max_1mr_eulerian=max_1mr_eul, max_Pdev_eulerian=max_Pdev_eul,
                              max_1mr_lagrangian=max_1mr_lag, max_Pdev_lagrangian=max_Pdev_lag,
                              rows_eulerian=rows_eulerian, rows_lagrangian=rows_lagrangian)

    with open(RESULTS_DIR / "buffer_lagrangian_ownership_test.json", "w") as f:
        json.dump({"config": {"res_super": RES_SUPER, "boxsize_super": BOXSIZE_SUPER,
                              "res_sub_core": RES_SUB_CORE}, "results": results}, f, indent=2)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
