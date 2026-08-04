"""k-resolved re-check of the task-5 (complementary-mask-pair) rejection (RESULTS.md, twenty-first
session). The rejection was based on a real-space masked-region correlation (corr=0.12, rel_rms=
6.45) -- exactly the metric the user's critique showed is unreliable for the current method too
(real-space exterior corr swung from 0.80 to 0.65 between two observables while the PROPER
k-resolved full-field r(k) stayed at ~0.999+ for both). Re-checking whether the complementary-
mask-pair construction's rejection survives a proper k-resolved analysis, or was itself partly a
metric artifact.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

import buffer_width_test as bwt
from checkpointed_monolithic import run_no_split_checkpointed
from checkpointed_complementary_mask_pair import run_complementary_mask_pair_subbox_checkpointed
from kband_gradient_diagnostics import kbinned_vector_diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0
K_SCIENCE_MAX = 0.1


def scalar_mono(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_full):
    out = run_no_split_checkpointed(cosmo, q_full, grad_phi_ini_full, grad_inv_mu2_full,
                                    bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P,
                                    cs=bwt.CS, tau=bwt.TAU, use_checkpoint=True)
    pos = out["pos"].reshape(-1, 3)
    mesh = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta = scatter(mesh, pos, q_full.shape[0], bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    core = delta[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE]
    return 0.5 * jnp.sum(core ** 2)


def scalar_cmp(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, lo_cb, hi_cb, buf_cells):
    pos_c, n_part_c, boxsize_c, res_c = run_complementary_mask_pair_subbox_checkpointed(
        cosmo, q_grid, grad_phi_ini_full, grad_inv_mu2_full, lo_cb, hi_cb, use_checkpoint=True)
    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2)
    core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE,
                        buf_cells:buf_cells + bwt.RES_SUB_CORE]
    return 0.5 * jnp.sum(core ** 2)


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    buf_cells = int(round(B_MPC / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    q_full = q_grid.reshape(-1, 3)
    print("=== complementary-mask-pair grad (checkpointed) ===")
    grad_cmp_phi, _ = jax.grad(scalar_cmp, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_cb, hi_cb, buf_cells)
    grad_cmp_phi = onp.asarray(grad_cmp_phi)

    print("=== monolithic grad (checkpointed) ===")
    grad_mono_phi, _ = jax.grad(scalar_mono, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full)
    grad_mono_phi = onp.asarray(grad_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

    rows_full = kbinned_vector_diagnostics(grad_cmp_phi, grad_mono_phi, bwt.BOXSIZE_SUPER,
                                           bwt.RES_SUPER, K_SCIENCE_MAX)
    print(f"\nk-resolved r(k), FULL (unmasked) gradient field, complementary-mask-pair vs mono, k<{K_SCIENCE_MAX}:")
    for r in rows_full:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:4d})  r={r['r']:.4f}  amp_ratio={r['amp_ratio']:.4f}")
    print(f"\n(comparison: current single-channel-ghost method's full-field k-resolved r(k) was ~0.99+ throughout)")

    with open(RESULTS_DIR / "vjp_kresolved_complementary.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "k_science_max": K_SCIENCE_MAX},
                  "rows_full_unmasked": rows_full}, f, indent=2)


if __name__ == "__main__":
    main()
