"""k-resolved re-analysis of the task-4 exterior-gradient finding (RESULTS.md, twenty-first
session), per the user's critique: corr=0.80/rel_rms=0.745 are real-space scalars over a field
containing chaotic small scales -- exactly the failure mode this project's own k-resolved rule
exists to catch, and rel_rms carries no information beyond (corr, std_ratio) for zero-mean fields
(verified algebraically: rel_rms^2 = s^2 - 2*r*s + 1). This script:
  1. Recomputes grad_mono_phi, grad_tiled_phi (same validated checkpointed pipelines, same
     observable 0.5*sum(delta_core**2) -- no new computation beyond what task 4 already did,
     just keeping the arrays around for k-resolved analysis instead of collapsing to two scalars).
  2. r(k) binned for k<0.1 on the FULL (unmasked) gradient field -- the primary analysis, avoiding
     spectral leakage from masking a ~22%-of-volume interior cavity.
  3. r(k) binned for k<0.1 on the EXTERIOR-MASKED gradient field, as a secondary check (flagged
     leakage caveat).
  4. ||grad_mono_ext|| / ||grad_mono_int|| -- how much of the TRUE gradient's total power actually
     lives in the exterior direction, which sets how much task 4's finding matters in practice.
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
from checkpointed_buffered_subbox import run_open_buffered_subbox_checkpointed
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


def scalar_tiled(grad_phi_ini_full, grad_inv_mu2_full, cosmo, q_grid, lo_cb, hi_cb, buf_cells):
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_checkpointed(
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

    ext_mask = onp.ones((bwt.RES_SUPER,) * 3, dtype=bool)
    ext_mask[lo_cb:hi_cb, lo_cb:hi_cb, lo_cb:hi_cb] = False
    int_mask = ~ext_mask

    q_full = q_grid.reshape(-1, 3)
    print("=== tiled grad (checkpointed) ===")
    grad_tiled_phi, _ = jax.grad(scalar_tiled, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_cb, hi_cb, buf_cells)
    grad_tiled_phi = onp.asarray(grad_tiled_phi)

    print("=== monolithic grad (checkpointed) ===")
    grad_mono_phi, _ = jax.grad(scalar_mono, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full)
    grad_mono_phi = onp.asarray(grad_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

    # real-space scalars, for continuity with the original (now-critiqued) report
    ext_mono = grad_mono_phi[ext_mask]; ext_tiled = grad_tiled_phi[ext_mask]
    corr_ext = float(onp.corrcoef(ext_mono.ravel(), ext_tiled.ravel())[0, 1])
    std_ratio_ext = float(ext_tiled.std() / (ext_mono.std() + 1e-300))
    print(f"\n[real-space, for reference] exterior corr={corr_ext:.4f} std_ratio={std_ratio_ext:.4f}  "
          f"(rel_rms^2 should equal std_ratio^2 - 2*corr*std_ratio + 1 = "
          f"{std_ratio_ext**2 - 2*corr_ext*std_ratio_ext + 1:.4f})")

    # 1. norm ratio: how much of the TRUE gradient's power is in the exterior direction
    norm_mono_ext = float(onp.linalg.norm(grad_mono_phi[ext_mask]))
    norm_mono_int = float(onp.linalg.norm(grad_mono_phi[int_mask]))
    print(f"\n||grad_mono_ext|| = {norm_mono_ext:.6e}   ||grad_mono_int|| = {norm_mono_int:.6e}   "
          f"ratio = {norm_mono_ext/norm_mono_int:.4f}")

    # 2. k-resolved r(k), FULL (unmasked) field -- primary analysis, no leakage
    rows_full = kbinned_vector_diagnostics(grad_tiled_phi, grad_mono_phi, bwt.BOXSIZE_SUPER,
                                           bwt.RES_SUPER, K_SCIENCE_MAX)
    print(f"\nk-resolved r(k), FULL (unmasked) gradient field, k<{K_SCIENCE_MAX}:")
    for r in rows_full:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:4d})  r={r['r']:.4f}  amp_ratio={r['amp_ratio']:.4f}")

    # 3. k-resolved r(k), EXTERIOR-MASKED field -- secondary check, leakage caveat
    grad_mono_ext_field = grad_mono_phi * ext_mask[..., None]
    grad_tiled_ext_field = grad_tiled_phi * ext_mask[..., None]
    rows_ext = kbinned_vector_diagnostics(grad_tiled_ext_field, grad_mono_ext_field, bwt.BOXSIZE_SUPER,
                                          bwt.RES_SUPER, K_SCIENCE_MAX)
    print(f"\nk-resolved r(k), EXTERIOR-MASKED field (leakage caveat: masking a "
          f"~{int_mask.sum()/int_mask.size*100:.0f}%-of-volume cavity), k<{K_SCIENCE_MAX}:")
    for r in rows_ext:
        print(f"  k={r['k']:.4f} (n={r['n_modes']:4d})  r={r['r']:.4f}  amp_ratio={r['amp_ratio']:.4f}")

    with open(RESULTS_DIR / "vjp_kresolved_analysis.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "k_science_max": K_SCIENCE_MAX},
                  "real_space_reference": {"corr_ext": corr_ext, "std_ratio_ext": std_ratio_ext},
                  "norm_ratio_mono_ext_over_int": norm_mono_ext / norm_mono_int,
                  "rows_full_unmasked": rows_full, "rows_exterior_masked": rows_ext}, f, indent=2)


if __name__ == "__main__":
    main()
