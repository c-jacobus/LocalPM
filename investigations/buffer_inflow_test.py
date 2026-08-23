"""Does the particle inflow BC (`buffer_inflow_bc.py`) recover the accuracy of a WIDER buffer at a
CHEAPER (narrower) buffer's own mesh cost? Same k-resolved methodology as `buffer_kband_
convergence.py` (this project's own established convention), same b=100 config (the buffer width
where the missing-particles deficit is worst and the existing fix -- widening to 150 -- costs the
most extra mesh volume), sweeping `shell_width` (in cells) to find whether ANY inflow-BC setting
beats or matches the existing widen-to-150/200 fix's own accuracy at b=100's cheaper cost.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, lowest_individual_modes, K_SCIENCE_MAX, N_LOWEST_MODES
from buffer_inflow_bc import run_open_buffered_subbox_inflow
from discodj.core.scatter_and_gather import scatter

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
B = 100.0


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    buf_cells = int(round(B / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    print(f"b={B}, buf_cells={buf_cells}, dx={bwt.DX:.4f}")

    rows_out = {}
    for shell_width in [0, 1, 2, 3, 5]:
        pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_inflow(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, shell_width=shell_width)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE]
        rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE,
                                   K_SCIENCE_MAX, B)
        max_1mr = max(r["one_minus_r"] for r in rows)
        max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
        label = f"shell_width={shell_width}"
        print(f"[{label}] max(1-r) k<0.1={max_1mr:.5f}  max|amp_ratio-1| k<0.1={max_ampdev:.5f}")
        rows_out[str(shell_width)] = {"max_1mr": max_1mr, "max_ampdev": max_ampdev}

    print("\nreference numbers (buffer_kband_convergence.json, no inflow BC):")
    print("  b=100 (shell_width=0 above): max_1mr=0.00096  max_ampdev=0.00061")
    print("  b=200 (2x the mesh volume): max_1mr=0.00027  max_ampdev=0.00095")

    with open(RESULTS_DIR / "buffer_inflow_test.json", "w") as f:
        json.dump({"b": B, "buf_cells": buf_cells, "rows": rows_out}, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'buffer_inflow_test.json'}")


if __name__ == "__main__":
    main()
