"""Complementary-mask-pair exterior-force construction (RESULTS.md, twenty-first session, task 5
-- triggered now that task 4 found a real, partial Jacobian defect: exterior-gradient corr=0.80,
rel_rms=0.75, vs the interior sanity check's corr=0.99).

Current (validated, excellent-forward-accuracy) method: ghosts for the open-domain Laplacian =
phi_2LPT sourced by the FULL super-box density, read off at the core+buffer boundary. By
linearity this already implicitly contains both the interior's and exterior's contribution to the
boundary potential -- but delivers ALL of the exterior's influence through a single channel (the
boundary VALUES of an iteratively-relaxed, subcycled hyperbolic PDE), which is plausibly why its
Jacobian w.r.t. exterior ICs is degraded relative to its (near-perfect) forward-value accuracy:
the relaxation's OWN sensitivity to boundary perturbations need not equal its sensitivity to bulk
source perturbations.

Proposed fix (the user's spec, distinct from the earlier "homogeneous ghosts + masked exterior
force" combination already tried and found NOT to be the correct pairing): split delivery into
TWO channels instead of one --
  ghosts = phi_2LPT[delta_2lpt * 1_interior]   (boundary condition sourced by INTERIOR mass only)
  a_ext  = -grad(phi_2LPT[delta_2lpt * 1_exterior])   (explicit, direct force from EXTERIOR mass,
                                                        added to the particle acceleration directly,
                                                        bypassing the PDE-relaxation channel)
These are complementary (interior_mask + exterior_mask = 1 everywhere) and non-overlapping. By
linearity of the 2LPT-sourced Poisson solve, ghosts + (the boundary values of what a_ext's
potential would contribute) sum to the SAME total boundary potential as the current method's
phi_2lpt_full -- so this is not new physics, only a different BOOKKEEPING of how the exterior's
influence reaches the interior particles, which is exactly what might change the JACOBIAN
structure without necessarily changing the forward value much.
"""
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather


def run_complementary_mask_pair_subbox(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi):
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

    interior_mask = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
    interior_mask = interior_mask.at[lo:hi, lo:hi, lo:hi].set(1.0)
    exterior_mask = 1.0 - interior_mask

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)

        delta_2lpt_interior = delta_2lpt_full * interior_mask
        delta_2lpt_exterior = delta_2lpt_full * exterior_mask
        phi_2lpt_interior = driver.fft_poisson_solve(delta_2lpt_interior, bwt.BOXSIZE_SUPER)
        phi_2lpt_exterior = driver.fft_poisson_solve(delta_2lpt_exterior, bwt.BOXSIZE_SUPER)

        ghosts = {
            "x_lo": phi_2lpt_interior[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_interior[hi % bwt.RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_interior[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_interior[lo:hi, hi % bwt.RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_interior[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_interior[lo:hi, lo:hi, hi % bwt.RES_SUPER],
        }
        a_ext_grid_full = [-gradient(phi_2lpt_exterior, bwt.DX, axis=ax) for ax in range(3)]
        # crop to the local core+buffer footprint so `gather` (which expects a field array shaped
        # (res_local,)*3) can be evaluated against x_mid, which is in LOCAL (shifted-to-origin)
        # coordinates matching delta_actual/phi -- not the full-box coordinate system
        a_ext_grid = [a_ext_grid_full[ax][lo:hi, lo:hi, lo:hi] for ax in range(3)]

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid_local = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid_local = jnp.stack([gather(acc_grid_local[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                        boxsize=boxsize_local, dtype_num=64, worder=2)
                                 for ax in range(3)], axis=-1)
        A_mid_ext = jnp.stack([gather(a_ext_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                      boxsize=boxsize_local, dtype_num=64, worder=2)
                              for ax in range(3)], axis=-1)
        A_mid = A_mid_local + A_mid_ext

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
