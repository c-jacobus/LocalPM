"""L_core scan, budget-appropriate substitute (RESULTS.md, twenty-first session, task 3). The
user's literal spec (L_core in {2000,3000} at fixed b=100) needs a proportionally larger
super-box for context (L_core=2000 alone would equal the CURRENT super-box's full size) --
infeasible on a single 12GB GPU given this session's memory findings. This tests the same
physical question (does the buffer width needed for a given science-band accuracy stay FIXED in
absolute Mpc as L_core changes, or does it need to scale with L_core?) from the other direction:
shrinking L_core to 500 within the EXISTING super-box (same RES_SUPER=256, BOXSIZE_SUPER=2000,
same seed), at the SAME fixed b=100. If b=100 gives comparable science-band accuracy at L_core=500
as it did at L_core=1000 (already established: max(1-r)=0.00096, max|amp_ratio-1|=0.00061), that
is real (if partial-range) evidence for "b is a fixed physical scale, not proportional to L_core",
which is what the tiling-economics argument for very large lightcones needs.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, lowest_individual_modes, K_SCIENCE_MAX

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0
RES_SUB_CORE_500 = 64                      # 500 / DX(7.8125) = 64 exactly
CENTER = bwt.RES_SUPER // 2                # 128
LO_CORE_500 = CENTER - RES_SUB_CORE_500 // 2   # 96
HI_CORE_500 = CENTER + RES_SUB_CORE_500 // 2   # 160
BOXSIZE_SUB_CORE_500 = RES_SUB_CORE_500 * bwt.DX  # 500.0


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()

    print("=== reference (monolithic, also warm-up) ===")
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[LO_CORE_500:HI_CORE_500, LO_CORE_500:HI_CORE_500, LO_CORE_500:HI_CORE_500])
    print(f"L_core=500 ref core stats: std={delta_ref_core.std():.4f}")

    print("=== periodic sub-box (L_core=500) ===")
    pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, LO_CORE_500, HI_CORE_500)
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
    rel_rms_b = float(onp.linalg.norm(delta_b - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    rows_b = kbinned_diagnostics(delta_b, delta_ref_core, BOXSIZE_SUB_CORE_500, RES_SUB_CORE_500, K_SCIENCE_MAX, 0)
    max_1mr_b = max(r["one_minus_r"] for r in rows_b)
    print(f"periodic (L_core=500): rel_rms={rel_rms_b:.4f}  max(1-r) k<0.1={max_1mr_b:.5f}")

    print(f"=== open+buffered (L_core=500, b={B_MPC}) ===")
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = LO_CORE_500 - buf_cells, HI_CORE_500 + buf_cells
    pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    delta_c_core = delta_c_full[buf_cells:buf_cells + RES_SUB_CORE_500,
                                buf_cells:buf_cells + RES_SUB_CORE_500,
                                buf_cells:buf_cells + RES_SUB_CORE_500]
    rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    rows = kbinned_diagnostics(delta_c_core, delta_ref_core, BOXSIZE_SUB_CORE_500, RES_SUB_CORE_500, K_SCIENCE_MAX, B_MPC)
    lowest = lowest_individual_modes(delta_c_core, delta_ref_core, BOXSIZE_SUB_CORE_500, RES_SUB_CORE_500, 4, B_MPC)

    print(f"b={B_MPC}, L_core=500: rel_rms={rel_rms:.4f}")
    print(f"  k_F(core)={2*onp.pi/BOXSIZE_SUB_CORE_500:.5f}")
    for r in lowest:
        print(f"    k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    for r in rows:
        print(f"    k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"  --> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")
    overhead = (1 + 2 * B_MPC / BOXSIZE_SUB_CORE_500) ** 3
    print(f"  overhead at L_core=500, b=100: {overhead:.3f}x")

    with open(RESULTS_DIR / "lcore_scan_500.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "l_core_mpc": BOXSIZE_SUB_CORE_500, "k_science_max": K_SCIENCE_MAX},
                  "periodic": {"rel_rms": rel_rms_b, "max_1mr_science_band": max_1mr_b},
                  "buffered": {"rel_rms": rel_rms, "rows": rows, "lowest_modes": lowest,
                              "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_ampdev,
                              "overhead": overhead}}, f, indent=2)


if __name__ == "__main__":
    main()
