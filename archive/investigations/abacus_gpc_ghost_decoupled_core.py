"""Per direct user request: assemble a REAL 2 Gpc/h volume from 8x 1 Gpc/h chunks, at the finest
NATIVE (no-upsampling) Abacus IC resolution that's actually tractable, using the intended
aperiodic (open-boundary + buffer + particle-inflow-BC) mechanism -- "exactly as true inference
would be."

Core design decision, made explicitly rather than by default: the CORE (per-chunk) dynamics use
Abacus's own native `ic_dens_N1152.asdf` (dx=1.736111 Mpc/h, giving RES=576 per 1 Gpc/h chunk core
-- 2x finer than anything used at MULTI-CHUNK scale earlier this session, with NO upsampling).
`ic_dens_N2048` (RES=1024/chunk) was considered but not used for the GHOST/super-box source: a
FULL native super-box at that resolution (`q`/`grad_phi_ini`/`grad_inv_mu2` at RES=2048 for the
whole 2000 Mpc/h box) would need `>200GB` per array in float64 and is not attempted this session
(flagged as the natural target once real chunking/streaming infrastructure -- the SAME
infrastructure being built in parallel per the user's own explicit instruction -- exists).

Ghost/buffer source: this project's own already-validated GHOST-MESH-DECOUPLING technique
(`lightcone4_extract.py`: "the boundary/ghost channel is smooth and doesn't need fine resolution")
-- reused directly here via the ALREADY-CACHED, ALREADY-VALIDATED native RES_SUPER=576 (N576,
dx=3.472222, exactly 2x coarser than the N1152 core) full-2000-Mpc/h-box kernels built earlier this
session (`abacus_matched_ic_500mpc_openboundary_full2000.py`'s own `full_kernels_res576.npz`) --
ZERO new super-box building needed. N576 and N1152 are the SAME real Abacus realization at two
resolutions (not independent draws), so this is an exact, physically-consistent coarse-graining,
not an approximation invented for convenience.

Per-chunk LOCAL density (core+buffer) is cropped DIRECTLY from `ic_dens_N1152.asdf` via a plain
NumPy slice on the lazily-opened ASDF array -- measured directly (not assumed) to cost about the
same I/O/decompression time as loading the whole file (~5s for a 692^3 crop out of a 1152^3
array), so no further "streaming" cleverness was attempted for this piece; the file is opened
ONCE and reused across all 8 chunks' own crops.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, kernelsplit, hyperbolic
from hyppm.operators import gradient, apply_laplacian
from hyppm.ic.local_2lpt import fft_2lpt
from abacus_openboundary_inflow_core import chunked_ghost_density


def fine_range_to_coarse_idx(lo_fine, hi_fine, ghost_factor, res_ghost):
    """Maps a FINE-grid global index range [lo_fine, hi_fine) (may be negative/>=res_super_fine,
    periodic) onto the coarser ghost mesh's own index array of the SAME length, via NEAREST-CELL
    (integer-divide) lookup -- reused directly from `lightcone4_extract.py`'s own already-
    validated `_fine_range_to_ghost_idx` pattern."""
    fine_idx = onp.arange(lo_fine, hi_fine)
    ghost_idx = (fine_idx // ghost_factor) % res_ghost
    return jnp.asarray(ghost_idx)


def fine_single_to_coarse_idx(fine_idx_wrapped, ghost_factor, res_ghost):
    return int(fine_idx_wrapped // ghost_factor) % res_ghost


def run_chunk_ghost_decoupled(
    cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
    q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
    res_local, boxsize_local, dx_local,
    res_ghost, boxsize_ghost, dx_ghost,
    lo_fine, hi_fine,  # this chunk's own GLOBAL fine-grid index bounds (cubic: same on x/y/z)
    a_ini, a_end, n_p, cs=1.0,
    shell_width=10, chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
    apply_correction=True, warm_start_predictor="growth_scaled",
    warmstart_step0=1000, warmstart_per_step=0,
    timing=None,
):
    """One chunk's own full BullFrog dynamics, open boundary + buffer + particle-inflow BC,
    ghost source on a COARSER, already-cached mesh. `timing` (optional dict) gets per-step wall
    times appended under key 'step_times' if provided."""
    t_start = time.time()
    ghost_factor = int(round(dx_ghost / dx_local))
    assert abs(ghost_factor * dx_local - dx_ghost) < 1e-6, \
        f"dx_ghost={dx_ghost} must be an exact integer multiple of dx_local={dx_local}"

    k_f_ghost = 2 * onp.pi / boxsize_ghost
    tau = float(hyperbolic.critical_damping(cs, k_f_ghost))

    if apply_correction:
        c0, c1, c2 = kernelsplit.refit_composite_ratio(res_local, boxsize_local)
        c0, c1, c2 = float(c0), float(c1), float(c2)
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    dtype = jnp.float64
    n_part_local = q_local.shape[0]
    n_part_ghost_full = q_ghost_flat.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    kernel_local = driver.precompute_poisson_kernel(shape_local, boxsize_local, dtype_num=64)
    kernel_ghost = driver.precompute_poisson_kernel((res_ghost,) * 3, boxsize_ghost, dtype_num=64)
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64,
                     worder=2, chunk_size=chunk_size_local)
    phi = driver.fft_poisson_solve_precomputed(delta0, kernel_local).astype(dtype)
    phi_prev = phi

    idx_x = fine_range_to_coarse_idx(lo_fine, hi_fine, ghost_factor, res_ghost)
    idx_y, idx_z = idx_x, idx_x  # cubic, same range on all 3 axes
    idx_lo = fine_single_to_coarse_idx((lo_fine - 1) % (res_ghost * ghost_factor), ghost_factor,
                                       res_ghost)
    idx_hi = fine_single_to_coarse_idx(hi_fine % (res_ghost * ghost_factor), ghost_factor, res_ghost)

    if shell_width > 0:
        shell_lo = shell_width * dx_local
        shell_hi = (res_local - shell_width) * dx_local
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    for n in range(n_p):
        t_step0 = time.time()
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
        deta_max = float(hyperbolic.max_stable_deta(dx_local, cs, safety=0.9))
        m_n_val = max(int(onp.round(d_etas[n] / deta_max)), 4)
        deta_n_val = d_etas[n] / m_n_val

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
            delta_2lpt_ghost = chunked_ghost_density(q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
                                                     D_mid, E_mid, res_ghost, boxsize_ghost,
                                                     n_chunks_ghost, dtype=dtype)
        else:
            x_2lpt_ghost_full = q_ghost_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_ghost_flat,
                                                                   gm_ghost_flat)
            mesh0_ghost = jnp.zeros((res_ghost,) * 3, dtype=dtype)
            delta_2lpt_ghost = scatter(mesh0_ghost, x_2lpt_ghost_full, n_part_ghost_full, res_ghost,
                                       boxsize_ghost, dtype_num=64, worder=2,
                                       chunk_size=chunk_size_ghost)
        phi_for_ghosts = driver.fft_poisson_solve_precomputed(delta_2lpt_ghost, kernel_ghost)
        ghosts = {
            "x_lo": phi_for_ghosts[idx_lo][idx_y][:, idx_z],
            "x_hi": phi_for_ghosts[idx_hi][idx_y][:, idx_z],
            "y_lo": phi_for_ghosts[idx_x][:, idx_lo][:, idx_z],
            "y_hi": phi_for_ghosts[idx_x][:, idx_hi][:, idx_z],
            "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_lo],
            "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_hi],
        }

        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            from buffer_width_test import apply_laplacian_open_xyz
            lphi = apply_laplacian_open_xyz(phi_c, dx_local, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * tau * deta_n_val) * phi_prev_c
                  + cs ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * tau * deta_n_val)
            return (phi_next, phi_c), None

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        phi_ws, phi_prev_ws = phi, phi_prev
        if extra > 0:
            (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi, phi_prev), None,
                                                    length=extra)
        (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi_ws, phi_prev_ws), None,
                                              length=m_n_val)

        if apply_correction:
            Ls = apply_laplacian(delta_res_frozen, dx_local)
            phi_corrected = c0 * phi_c + c1 * delta_res_frozen + c2 * Ls
        else:
            phi_corrected = phi_c
        acc_grid = [-gradient(phi_corrected, dx_local, axis=ax) for ax in range(3)]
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
        x.block_until_ready()
        step_wall = time.time() - t_step0
        if timing is not None:
            timing.setdefault("step_times", []).append(step_wall)
        print(f"    [step {n+1}/{n_p}] m_n={m_n_val} wall={step_wall:.1f}s", flush=True)

    if timing is not None:
        timing["chunk_total"] = time.time() - t_start
    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
