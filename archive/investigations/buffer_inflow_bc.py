"""Idea #9 (step 3 of the user's own ordered plan): particle inflow boundary condition for the
tiling buffer. The twenty-fifth session's own root-cause chase found the res_super=512 low-k
anomaly's mechanism is MISSING PARTICLES, not bad boundary VALUES: real mass streams away from a
chunk's own outer edge over the run (genuine density deficit, delta~-0.87, near-vacuum), with
NOTHING replacing it, since each chunk's particle set is extracted once and never resupplied --
confirmed by the "oracle ghosts" null result (handing the chunk the TRUE boundary VALUES changed
nothing, 0.09069->0.09077). The already-adopted fix (widening the buffer 100->150 Mpc/h) works by
giving the buffer-decay mechanism more distance to suppress this, at ~1.6-1.8x more mesh volume.

This tests the user's own proposed ALTERNATIVE fix: a particle INFLOW boundary condition -- each
step, RESET the outermost shell's particles' position AND momentum to their 2LPT-predicted values
(measured, in the twenty-fifth session's own account, as far more accurate there than the tiled
dynamical result) instead of letting the local, particle-depleted dynamics evolve them -- directly
addressing the missing-particles mechanism (resupplying the shell with a good approximation every
step) rather than paying for more buffer volume to dilute its effect.

Built as a duplicate of the ALREADY-VALIDATED `buffer_width_test.run_open_buffered_subbox`
(shell_width=0 reproduces it exactly -- verified below) rather than editing it, per this project's
own convention.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit


def run_open_buffered_subbox_inflow(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi,
                                    shell_width=0):
    """Duplicate of `bwt.run_open_buffered_subbox`, with an added particle inflow BC: every
    BullFrog step, particles within `shell_width` CELLS of the local cube's own outer boundary
    (any of the 6 faces) have their post-kick position AND momentum overridden by the 2LPT
    prediction at that step's own new D/a, instead of the locally-evolved dynamical value.
    `shell_width=0` disables this (exact regression match to the original function)."""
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

    # Shell mask, in the LOCAL coordinate frame (q_local's own convention: 0-based from this
    # cube's own corner) -- STATIC (doesn't change step to step; based on q_local, the Lagrangian
    # grid position, matching this project's own "extract once" convention for WHICH particles
    # belong to this chunk -- the shell membership test itself doesn't need to track the particle's
    # CURRENT position, since q_local already tells us which Lagrangian cell, hence which face
    # distance, each particle started at).
    if shell_width > 0:
        shell_lo = shell_width * bwt.DX
        shell_hi = (res_local - shell_width) * bwt.DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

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
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
        }

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-bwt.gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        if in_shell is not None:
            D_new = schedule["all_D"][n + 1]
            a_new = schedule["all_a"][n + 1]
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, grad_phi_ini_local, grad_inv_mu2_local)
            pi_2lpt_local_new = grad_phi_ini_local + dEdD_new * grad_inv_mu2_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


if __name__ == "__main__":
    print("=== Regression check: shell_width=0 must match bwt.run_open_buffered_subbox exactly ===")
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    lo, hi = bwt.LO_CORE - 13, bwt.HI_CORE + 13   # buf_cells for b=100 (100/7.8125=12.8 -> 13)

    pos_ref, n_part_ref, boxsize_ref, res_ref = bwt.run_open_buffered_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    pos_dup, n_part_dup, boxsize_dup, res_dup = run_open_buffered_subbox_inflow(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, shell_width=0)
    rel = float(jnp.linalg.norm(pos_dup - pos_ref) / jnp.linalg.norm(pos_ref))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-13, "Duplicate does NOT match bwt.run_open_buffered_subbox at shell_width=0!"
    print("  PASS.")
