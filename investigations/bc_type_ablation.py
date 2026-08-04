"""BC-type ablation at fixed buffer b=50 (RESULTS.md, "sixteenth session" follow-up): isolates the
value of the analytic 2LPT-at-current-D boundary condition specifically, by comparing it against
three alternatives at the SAME buffer width: (1) 2LPT-at-current-D (the validated choice from
buffer_width_test.py), (2) 2LPT frozen at the IC (z=49) -- the fifteenth session's original,
wrong-by-~50x-in-growth choice, (3) zero-Dirichlet ghosts (phi=0 always at the boundary -- the
crudest possible open BC), (4) periodic (`run_periodic_subbox`'s own result, reused).

Reuses buffer_width_test.py's machinery directly (same super-box setup, same reference, same
core+buffer geometry at b=50) to keep this an apples-to-apples comparison.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_FIXED = 50.0


def run_open_buffered_subbox_variant(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, ghost_mode):
    """Same as buffer_width_test.run_open_buffered_subbox, but with a selectable ghost_mode:
    'dynamic_2lpt' (the validated default), 'frozen_2lpt' (evaluated once at a_ini, held fixed),
    'zero' (phi=0 always)."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = bwt.extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * bwt.DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    zero_face = jnp.zeros((res_local, res_local), dtype=dtype)

    frozen_ghosts = None
    if ghost_mode == "frozen_2lpt":
        D_ini = forcesplit.growth_D(cosmo, bwt.A_INI)
        E_ini = forcesplit.growth_E(cosmo, bwt.A_INI)
        x_2lpt_full_ini = q_full + forcesplit.psi_2lpt(D_ini, E_ini, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_ini = scatter(mesh0_super, x_2lpt_full_ini, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                 dtype_num=64, worder=2)
        phi_2lpt_ini = driver.fft_poisson_solve(delta_2lpt_ini, bwt.BOXSIZE_SUPER)
        frozen_ghosts = {
            "x_lo": phi_2lpt_ini[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_ini[hi % bwt.RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_ini[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_ini[lo:hi, hi % bwt.RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_ini[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_ini[lo:hi, lo:hi, hi % bwt.RES_SUPER],
        }

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        if ghost_mode == "dynamic_2lpt":
            x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
            mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
            delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                      dtype_num=64, worder=2)
            phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
                "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
                "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
                "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
                "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
                "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
            }
        elif ghost_mode == "frozen_2lpt":
            ghosts = frozen_ghosts
        elif ghost_mode == "zero":
            ghosts = {"x_lo": zero_face, "x_hi": zero_face, "y_lo": zero_face,
                     "y_hi": zero_face, "z_lo": zero_face, "z_hi": zero_face}
        else:
            raise ValueError(ghost_mode)

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = 2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res)
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)

    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    pos_b, n_part_b, boxsize_b, res_b = bwt.run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, bwt.LO_CORE, bwt.HI_CORE)
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))
    diff_b = delta_b - delta_ref_core
    rel_rms_periodic = float(onp.linalg.norm(diff_b) / (onp.linalg.norm(delta_ref_core) + 1e-300))

    buf_cells = int(round(B_FIXED / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells

    results = {"periodic": rel_rms_periodic}
    print(f"periodic: rel_rms = {rel_rms_periodic:.4f}")
    for mode in ["dynamic_2lpt", "frozen_2lpt", "zero"]:
        pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_variant(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, mode)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE]
        diff = delta_c_core - delta_ref_core
        rel_rms = float(onp.linalg.norm(diff) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        results[mode] = rel_rms
        print(f"{mode}: rel_rms = {rel_rms:.4f}")

    with open(RESULTS_DIR / "bc_type_ablation.json", "w") as f:
        json.dump({"config": {"buffer_mpc": B_FIXED}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
