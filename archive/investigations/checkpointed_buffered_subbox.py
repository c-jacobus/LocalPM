"""jax.checkpoint version of buffer_width_test.run_open_buffered_subbox (RESULTS.md, twenty-first
session, task 4 follow-up). The un-checkpointed version's reverse-mode AD OOMs even for this
smaller tiled pipeline: with no checkpointing, backprop must retain all N_P=6 BullFrog steps'
full-resolution (256^3 ghost scatter) residuals simultaneously. Wrapping each step's body in
`jax.checkpoint` makes the backward pass RECOMPUTE each step's intermediates on demand from the
much smaller (carry, gp_full, gm_full) inputs instead of storing them -- the standard
compute-for-memory tradeoff. Math is IDENTICAL to the original function (verified below); this is
purely a memory-management refactor of an existing validated computation, not a new algorithm.
"""
import jax
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather


def run_open_buffered_subbox_checkpointed(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi,
                                          use_checkpoint=True):
    q_local, grad_phi_ini_local, grad_inv_mu2_local = bwt.extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * bwt.DX

    q_full = q_grid.reshape(-1, 3)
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

    def make_step(n):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)

        def step(x, pi, phi, phi_prev, gp_full, gm_full):
            gp_flat = gp_full.reshape(-1, 3)
            gm_flat = gm_full.reshape(-1, 3)
            x_mid = x + ddrift1_n * pi
            mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
            delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                                   dtype_num=64, worder=2)

            x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, gp_flat, gm_flat)
            mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
            delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER,
                                      bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
            phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
                "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
                "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
                "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
                "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
                "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
            }

            phi_c, phi_prev_c = phi, phi_prev
            for _ in range(m_n_val):
                delta_res = delta_actual - jnp.mean(delta_actual)
                lphi = bwt.apply_laplacian_open_xyz(phi_c, bwt.DX, ghosts)
                num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev_c
                      + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
                phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
                phi_c, phi_prev_c = phi_next, phi_c

            acc_grid = [-gradient(phi_c, bwt.DX, axis=ax) for ax in range(3)]
            A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                      boxsize=boxsize_local, dtype_num=64, worder=2)
                              for ax in range(3)], axis=-1)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return x1, pi1, phi_c, phi_prev_c
        return jax.checkpoint(step) if use_checkpoint else step

    for n in range(bwt.N_P):
        step_fn = make_step(n)
        x, pi, phi, phi_prev = step_fn(x, pi, phi, phi_prev, grad_phi_ini_grid, grad_inv_mu2_grid)

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
