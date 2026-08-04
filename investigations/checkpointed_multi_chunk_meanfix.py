"""Candidate fix for the twenty-second session's isolated fundamental-mode anomaly in the
multi-chunk resolution scan (RESULTS.md), testing the long-flagged-but-never-resolved concern from
CLAUDE.md's "Ablation 3, partial (delta-bar handling)":

`checkpointed_multi_chunk.py`'s per-substep field source does `delta_res = delta_actual -
jnp.mean(delta_actual)`, mirroring `hyperbolic._project_zero_mode`'s convention -- but that
convention's own docstring justifies it ONLY for the FULL periodic box, where the true global mean
of a density-contrast field is exactly zero by construction and the empirical mean is pure
CIC-deposit shot noise around that zero ("the true zero mode is fixed by the analytic 2LPT term").
For a CHUNK (a sub-region of the box), the LOCAL mean is NOT analogous shot noise -- it is real
large-scale signal (which part of the box's large-scale structure this particular chunk happens to
sit in) -- and `_project_zero_mode`'s box-level convention, applied at the chunk-local scale,
discards exactly the box-fundamental-scale information a chunk's own dynamics needs.

ONLY CHANGE from `checkpointed_multi_chunk.py`: `delta_res = delta_actual - jnp.mean(delta_actual)`
-> `delta_res = delta_actual` (no local-mean subtraction at all -- the correct zero mode for a
sub-region is the BOX's global mean, which is what would need to be subtracted if it were
available and nonzero here; since it is ~0 by the same periodic-box argument, "subtract nothing"
is the right no-op, not "subtract this chunk's own mean").
"""
import jax
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather

from multi_chunk_tiling import extract_cube_general, wrap_idx


def run_open_buffered_subbox_general_meanfix(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                             lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint=True):
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    res_local = hi_x - lo_x
    assert (hi_y - lo_y) == res_local and (hi_z - lo_z) == res_local, "chunks here are always cubic"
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

    RS = bwt.RES_SUPER
    idx_x, idx_y, idx_z = wrap_idx(lo_x, hi_x, RS), wrap_idx(lo_y, hi_y, RS), wrap_idx(lo_z, hi_z, RS)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RS), int(hi_x % RS)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RS), int(hi_y % RS)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RS), int(hi_z % RS)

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
            mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
            delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER,
                                      dtype_num=64, worder=2)
            phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
            }

            phi_c, phi_prev_c = phi, phi_prev
            for _ in range(m_n_val):
                delta_res = delta_actual   # FIX: no local-mean subtraction (see module docstring)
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
