"""z_init ablation (RESULTS.md, "sixteenth session" follow-up): z_init=3 vs 49, same seed, at the
buffer_width_test's own fixed b=50 config -- tests warm-start validity at this force resolution.
A later z_init means less total growth/dynamic range to resolve and a smaller eta_total (fewer
total substeps needed for the SAME N_p=6), but also a less-linear (more sharply-peaked, closer to
z=0's own nonlinearity) starting point for the same final redshift's structure -- worth knowing
whether the buffer-decay result holds up away from the fiducial z_init=49.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_FIXED = 50.0
Z_INIT_LIST = [49.0, 3.0]


def main():
    results = {}
    for z_init in Z_INIT_LIST:
        bwt.Z_INIT = z_init
        bwt.A_INI = 1.0 / (1.0 + z_init)

        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
        pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)

        mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
        delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
        delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

        pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, bwt.LO_CORE, bwt.HI_CORE)
        mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
        delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
        rel_rms_periodic = float(onp.linalg.norm(delta_b - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))

        buf_cells = int(round(B_FIXED / bwt.DX))
        lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
        pos_c, n_part_c, boxsize_c, res_c = bwt.run_open_buffered_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE]
        rel_rms_open = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))

        print(f"z_init={z_init}: periodic={rel_rms_periodic:.4f}  open(b=50)={rel_rms_open:.4f}")
        results[str(z_init)] = {"rel_rms_periodic": rel_rms_periodic, "rel_rms_open_b50": rel_rms_open}

    with open(RESULTS_DIR / "zinit_ablation.json", "w") as f:
        json.dump({"config": {"buffer_mpc": B_FIXED}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
