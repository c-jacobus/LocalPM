"""Particle inflow boundary condition, ported to the checkpointed/chunked open-boundary core used
by `abacus_matched_ic_500mpc_openboundary_clean.py` -- `checkpointed_multi_chunk.py` itself never
received this mechanism (only the older, unchunked `buffer_width_test.run_open_buffered_subbox`
did, via `buffer_inflow_bc.run_open_buffered_subbox_inflow`), so this is a fresh duplicate combining
both: `buffer_inflow_bc.py`'s own static-Lagrangian-shell-mask inflow BC (every step, particles
within `shell_width` cells of the LOCAL cube's own outer boundary have their position+momentum
overridden by the 2LPT prediction at that step's new D/a, instead of the locally-evolved dynamical
value -- directly resupplying the mass a real chunk boundary otherwise loses) + `checkpointed_multi_
chunk._run_open_buffered_subbox_core`'s own chunked scatter/gather, `apply_correction` (composite-
ratio force correction), `warm_start_predictor` (growth-scaled phi warm start), and `warmstart_
step0`/`warmstart_per_step` (periodic-to-open-BC transient relaxation) machinery -- needed because
`buffer_inflow_bc.py`'s own unchunked, eager-Python-loop implementation would OOM at this test's
particle counts (already confirmed: the plain full-superbox ghost scatter alone needs chunking at
n_part_full=24M on this hardware).

`shell_width=0` should reproduce `abacus_matched_ic_500mpc_openboundary_clean.py`'s own existing
result exactly (verified in `verify_inflow_core.py` before trusting any shell_width>0 result).
"""
import jax
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit, kernelsplit
from hyppm.operators import gradient, apply_laplacian
from hyppm.chunked import chunked_ghost_density
from discodj.core.scatter_and_gather import scatter, gather
from multi_chunk_tiling import extract_cube_general, wrap_idx

# `chunked_ghost_density` used to be defined here; PROMOTED into `hyppm.chunked` this session
# (see RESULTS.md) and now imported above rather than kept as a second, driftable copy -- every
# caller in this file is unaffected (same name, same signature, byte-identical implementation).


def run_open_buffered_subbox_inflow_checkpointed(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                                  lo, hi, shell_width=0,
                                                  chunk_size_local=None, chunk_size_full=None,
                                                  n_chunks_ghost=1,
                                                  apply_correction=False, warm_start_predictor=None,
                                                  warmstart_step0=0, warmstart_per_step=0):
    """Cubic-only convenience wrapper (SAME lo/hi on all 3 axes) -- kept unmodified for existing
    callers. Delegates to the general (per-axis) version below."""
    return run_open_buffered_subbox_inflow_checkpointed_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, lo, hi, lo, hi,
        shell_width=shell_width, chunk_size_local=chunk_size_local,
        chunk_size_full=chunk_size_full, n_chunks_ghost=n_chunks_ghost,
        apply_correction=apply_correction, warm_start_predictor=warm_start_predictor,
        warmstart_step0=warmstart_step0, warmstart_per_step=warmstart_per_step)


def run_open_buffered_subbox_inflow_checkpointed_general(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, shell_width=0,
        chunk_size_local=None, chunk_size_full=None,
        n_chunks_ghost=1,
        apply_correction=False, warm_start_predictor=None,
        warmstart_step0=0, warmstart_per_step=0):
    """General (per-axis lo/hi) version, needed for a multi-chunk tiling where different chunks
    occupy genuinely different (non-diagonal) positions in a 3D grid -- e.g. chunk (0,1,2) needs
    `lo_y != lo_x`, which the cubic-only wrapper above cannot express. Identical physics/mechanism
    to the cubic version (same inflow-BC, apply_correction, warm_start_predictor,
    chunked_ghost_density machinery); `run_open_buffered_subbox_inflow_checkpointed` with
    `lo_x=lo_y=lo_z` and `hi_x=hi_y=hi_z` reproduces this function exactly (verified directly,
    not assumed, in `verify_general_inflow_core.py`)."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    res_local = hi_x - lo_x
    assert (hi_y - lo_y) == res_local and (hi_z - lo_z) == res_local, "chunks here are always cubic"
    boxsize_local = res_local * bwt.DX

    q_full_flat = q_grid.reshape(-1, 3)
    gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
    gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full_flat.shape[0]

    if apply_correction:
        c0, c1, c2 = kernelsplit.refit_composite_ratio(res_local, boxsize_local)
        c0, c1, c2 = float(c0), float(c1), float(c2)
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2,
                     chunk_size=chunk_size_local)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    idx_x = wrap_idx(lo_x, hi_x, bwt.RES_SUPER)
    idx_y = wrap_idx(lo_y, hi_y, bwt.RES_SUPER)
    idx_z = wrap_idx(lo_z, hi_z, bwt.RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % bwt.RES_SUPER), int(hi_x % bwt.RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % bwt.RES_SUPER), int(hi_y % bwt.RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % bwt.RES_SUPER), int(hi_z % bwt.RES_SUPER)

    # Static Lagrangian shell mask -- IDENTICAL convention to buffer_inflow_bc.py: based on q_local
    # (this chunk's own unperturbed grid position), not the particle's current (evolving) position.
    if shell_width > 0:
        shell_lo = shell_width * bwt.DX
        shell_hi = (res_local - shell_width) * bwt.DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)

        if warm_start_predictor == "growth_scaled":
            a_n = float(schedule["all_a"][n + 1])
            a_prev = float(schedule["all_a"][n])
            gscale = forcesplit.growth_D(cosmo, a_n) / forcesplit.growth_D(cosmo, a_prev)
            phi = phi * gscale
            phi_prev = phi_prev * gscale
        elif warm_start_predictor is not None:
            raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2, chunk_size=chunk_size_local)

        if n_chunks_ghost > 1:
            delta_2lpt_full = chunked_ghost_density(q_full_flat, gp_full_flat, gm_full_flat, D_mid,
                                                    E_mid, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                                    n_chunks_ghost, dtype=dtype)
        else:
            x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
            mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
            delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER,
                                      bwt.BOXSIZE_SUPER, dtype_num=64, worder=2,
                                      chunk_size=chunk_size_full)
        phi_for_ghosts = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_for_ghosts[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_for_ghosts[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            lphi = bwt.apply_laplacian_open_xyz(phi_c, bwt.DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev_c
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            return (phi_next, phi_c), None

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        phi_ws, phi_prev_ws = phi, phi_prev
        if extra > 0:
            (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi, phi_prev), None,
                                                    length=extra)

        (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi_ws, phi_prev_ws), None,
                                              length=m_n_val)

        if apply_correction:
            Ls = apply_laplacian(delta_res_frozen, bwt.DX)
            phi_corrected = c0 * phi_c + c1 * delta_res_frozen + c2 * Ls
        else:
            phi_corrected = phi_c
        acc_grid = [-gradient(phi_corrected, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2,
                                  chunk_size=chunk_size_local)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        if in_shell is not None:
            D_new = schedule["all_D"][n + 1]
            a_new = schedule["all_a"][n + 1]
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x_2lpt_local_new = (q_local
                               + forcesplit.psi_2lpt(D_new, E_new, grad_phi_ini_local,
                                                     grad_inv_mu2_local))
            pi_2lpt_local_new = grad_phi_ini_local + dEdD_new * grad_inv_mu2_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

        x, pi, phi, phi_prev = x1, pi1, phi_c, phi_prev_c

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
