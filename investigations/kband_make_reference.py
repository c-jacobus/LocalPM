"""Compute and cache the expensive shared reference data for the k-band buffer convergence scan
(delta_ref_core from the full super-box production run, and the periodic sub-box result), so that
each buffer width can be evaluated in its OWN fresh process afterward -- avoiding the GPU memory
leak observed when looping over many buffer widths inside a single un-jitted python process (b=400
OOM'd after b=50/75/100/200 succeeded in the same process, on a 12GB Titan Xp)."""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics, lowest_individual_modes, K_SCIENCE_MAX

CACHE_DIR = Path("/scratch/users/jacobus/hyppm_runs/kband_cache")
CACHE_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])
    onp.save(CACHE_DIR / "delta_ref_core.npy", delta_ref_core)

    pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, bwt.LO_CORE, bwt.HI_CORE)
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
    onp.save(CACHE_DIR / "delta_periodic.npy", delta_b)

    rel_rms_b = float(onp.linalg.norm(delta_b - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
    lowest_b = lowest_individual_modes(delta_b, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE, 4, 0)
    print(f"periodic sub-box: rel_rms={rel_rms_b:.4f}")
    for r in lowest_b:
        print(f"  k={r['k']:.5f}  amp_ratio={r['amp_ratio']:.4f}")

    with open(RESULTS_DIR / "buffer_kband_convergence.json", "w") as f:
        json.dump({"config": {"k_science_max": K_SCIENCE_MAX,
                              "k_f_core": 2 * onp.pi / bwt.BOXSIZE_SUB_CORE},
                  "results": {"periodic": {"rel_rms": rel_rms_b, "lowest_modes": lowest_b}}}, f, indent=2)
    print("reference cached.")


if __name__ == "__main__":
    main()
