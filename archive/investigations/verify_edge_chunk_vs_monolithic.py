"""Decisive verification of the wraparound fix: run the EDGE-TOUCHING octant (0,0,0) -- core
[0:128)^3, buffer wraps to [-13:141) on all 3 axes -- through run_open_buffered_subbox_general,
and compare its evolved CORE density directly against the monolithic reference's corresponding
region. This is exactly how the real multi-chunk assembly will be judged, so it's the right test
(the earlier roll-based equivalence test had its own internal coordinate-convention mismatch, not
a bug in the real code, and is abandoned in favor of this more direct check)."""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics
from multi_chunk_tiling import run_open_buffered_subbox_general, chunk_bounds, BUF_CELLS


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()

    print("=== monolithic reference ===")
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = onp.asarray(scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER,
                                      bwt.BOXSIZE_SUPER, dtype_num=64, worder=2))

    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(0, 0, 0)  # core [0:128)^3, edge-touching
    delta_ref_core = delta_super[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z]  # no wrap needed for the CORE itself

    print("=== edge chunk (0,0,0), core+buffer wraps on all 3 axes ===")
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
        lo_x - BUF_CELLS, hi_x + BUF_CELLS, lo_y - BUF_CELLS, hi_y + BUF_CELLS,
        lo_z - BUF_CELLS, hi_z + BUF_CELLS)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    b = BUF_CELLS
    delta_c_core = delta_c_full[b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE, b:b + bwt.RES_SUB_CORE]

    rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / onp.linalg.norm(delta_ref_core))
    print(f"rel_rms (edge chunk vs monolithic) = {rel_rms:.4f}")
    print(f"(comparison: the SAME b=100 config, CENTERED chunk, gave rel_rms=0.105 all session)")

    rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, 0.1, 100.0)
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    print(f"--> max(1-r) k<0.1: {max_1mr:.5f}  (comparison: centered chunk gave 0.00096)")


if __name__ == "__main__":
    main()
