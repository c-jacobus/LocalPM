"""Forward-field sanity check for the complementary-mask-pair construction (RESULTS.md,
twenty-first session, task 5), same k-banded methodology as the rest of this investigation, at
the SAME b=100 already validated for the current (single-channel-ghost) method. Not expected to
be IDENTICAL to the current method's 0.1%-level science-band accuracy (this is genuinely
different bookkeeping of how exterior mass enters, even though both are physically well-motivated
constructions) -- the question is whether it's comparably good, not identical."""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, lowest_individual_modes, K_SCIENCE_MAX
from complementary_mask_pair import run_complementary_mask_pair_subbox

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()

    print("=== reference (monolithic) ===")
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    print(f"=== complementary-mask-pair, b={B_MPC} ===")
    pos_c, n_part_c, boxsize_c, res_c = run_complementary_mask_pair_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                buf_cells:buf_cells + bwt.RES_SUB_CORE]

    rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    rows = kbinned_diagnostics(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, K_SCIENCE_MAX, B_MPC)
    lowest = lowest_individual_modes(delta_c_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, 4, B_MPC)

    print(f"complementary-mask-pair b={B_MPC}: rel_rms={rel_rms:.4f}")
    for r in lowest:
        print(f"  k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    for r in rows:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:3d})  1-r={r['one_minus_r']:.5f}  amp_ratio={r['amp_ratio']:.4f}")
    max_1mr = max(r["one_minus_r"] for r in rows)
    max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
    print(f"  --> max(1-r) k<0.1: {max_1mr:.5f}   max|amp_ratio-1| k<0.1: {max_ampdev:.5f}")
    print(f"  (comparison: current single-channel-ghost method at b=100: max(1-r)=0.00096, max_ampdev=0.00061)")

    with open(RESULTS_DIR / "complementary_mask_pair_forward.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "k_science_max": K_SCIENCE_MAX},
                  "rel_rms": rel_rms, "rows": rows, "lowest_modes": lowest,
                  "max_1mr_science_band": max_1mr, "max_ampdev_science_band": max_ampdev}, f, indent=2)


if __name__ == "__main__":
    main()
