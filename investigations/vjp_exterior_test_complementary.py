"""VJP exterior-sensitivity test for the complementary-mask-pair construction (RESULTS.md,
twenty-first session, task 5), same methodology as vjp_exterior_test_checkpointed.py so the
result is directly comparable: does splitting exterior delivery into (interior-masked ghosts) +
(explicit exterior force) improve the exterior-gradient correlation from the current method's
corr=0.80, rel_rms=0.75?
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
from checkpointed_monolithic import run_no_split_checkpointed
from checkpointed_complementary_mask_pair import run_complementary_mask_pair_subbox_checkpointed

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_MPC = 100.0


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

    ext_mask = onp.ones((bwt.RES_SUPER,) * 3, dtype=bool)
    ext_mask[lo_cb:hi_cb, lo_cb:hi_cb, lo_cb:hi_cb] = False
    n_ext = int(ext_mask.sum())

    print("=== complementary-mask-pair grad (checkpointed) ===")
    t0 = time.time()
    q_full = q_grid.reshape(-1, 3)
    grad_cmp_phi, grad_cmp_mu2 = jax.grad(scalar_cmp, argnums=(0, 1))(
        grad_phi_ini_grid, grad_inv_mu2_grid, cosmo, q_grid, lo_cb, hi_cb, buf_cells)
    grad_cmp_phi = onp.asarray(grad_cmp_phi)
    print(f"cmp grad done in {time.time()-t0:.1f}s: std={grad_cmp_phi.std():.6e} "
          f"max|.|={onp.max(onp.abs(grad_cmp_phi)):.6e}")

    print("=== monolithic grad (checkpointed) ===")
    t0 = time.time()
    grad_mono_phi, grad_mono_mu2 = jax.grad(scalar_mono, argnums=(0, 1))(
        grad_phi_ini_grid.reshape(-1, 3), grad_inv_mu2_grid.reshape(-1, 3), cosmo, q_full)
    grad_mono_phi = onp.asarray(grad_mono_phi).reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    print(f"mono grad done in {time.time()-t0:.1f}s: std={grad_mono_phi.std():.6e} "
          f"max|.|={onp.max(onp.abs(grad_mono_phi)):.6e}")

    ext_mono = grad_mono_phi[ext_mask]
    ext_cmp = grad_cmp_phi[ext_mask]
    corr_ext = float(onp.corrcoef(ext_mono.ravel(), ext_cmp.ravel())[0, 1])
    rel_rms_ext = float(onp.linalg.norm(ext_cmp - ext_mono) / (onp.linalg.norm(ext_mono) + 1e-300))
    ratio_std_ext = float(ext_cmp.std() / (ext_mono.std() + 1e-300))

    int_mask = ~ext_mask
    int_mono = grad_mono_phi[int_mask]
    int_cmp = grad_cmp_phi[int_mask]
    corr_int = float(onp.corrcoef(int_mono.ravel(), int_cmp.ravel())[0, 1])
    rel_rms_int = float(onp.linalg.norm(int_cmp - int_mono) / (onp.linalg.norm(int_mono) + 1e-300))

    print(f"\nEXTERIOR region: corr={corr_ext:.4f}  rel_rms={rel_rms_ext:.4f}  "
          f"std_ratio(cmp/mono)={ratio_std_ext:.4f}")
    print(f"INTERIOR region (sanity check): corr={corr_int:.4f}  rel_rms={rel_rms_int:.4f}")
    print(f"\n(comparison: current single-channel-ghost method: exterior corr=0.7958, rel_rms=0.745, "
          f"std_ratio=1.23; interior corr=0.9914, rel_rms=0.131)")

    with open(RESULTS_DIR / "vjp_exterior_test_complementary.json", "w") as f:
        json.dump({"config": {"b_mpc": B_MPC, "observable": "0.5*sum(delta_core**2)"},
                  "n_ext_cells": n_ext,
                  "exterior": {"corr": corr_ext, "rel_rms": rel_rms_ext, "std_ratio": ratio_std_ext,
                              "grad_mono_std": float(ext_mono.std()), "grad_cmp_std": float(ext_cmp.std())},
                  "interior": {"corr": corr_int, "rel_rms": rel_rms_int,
                              "grad_mono_std": float(int_mono.std()), "grad_cmp_std": float(int_cmp.std())}},
                 f, indent=2)


if __name__ == "__main__":
    main()
