"""Open-boundary + buffer + 2LPT-ghost BullFrog chunk-runner: the production entry point for
running one chunk of a larger volume -- forward-only or gradient-based alike, via the exact same
code path (`jax.grad(run_chunk)` differentiates the same function `run_chunk` itself computes
with) -- per explicit user instruction: "ultimately, we should be using the exact same
infrastructure for everything, forward and gradient alike. HMC inference is the entire purpose of
this project, everything else is validation."

Promoted from `investigations/chunked_core.py` (see RESULTS.md for the full validation account:
byte-for-byte regression match against the three independent, previously-drifted investigation
lineages this consolidates, at two resolutions; a periodic-limit momentum-conservation check;
and a real, multi-chunk 2 Gpc/h volume assembled from native Abacus ICs matching real ground
truth to r(k)=1.0018 in the science band). `investigations/chunked_core.py` now re-exports this
module's own `run_chunk` for backward compatibility with existing investigation scripts/CLI
harnesses, rather than keeping a second copy of the implementation.

Architecture, briefly: a chunk's own core+buffer particles evolve under real N-body dynamics on a
LOCAL mesh (`res_local`), with a genuinely OPEN (non-periodic) boundary
(`operators.apply_laplacian_open_xyz`) fed by 2LPT-predicted ghost values from a (possibly
coarser, "ghost-mesh-decoupled") mesh spanning a larger volume (`res_ghost`). A particle-inflow
BC (`shell_width`) resupplies the outermost shell of the LOCAL mesh from its own 2LPT prediction
every step, offsetting the real, unavoidable missing-particle/outflow problem an open chunk with
finite-extent dynamics otherwise develops. Momentum is NOT expected to be exactly conserved for a
real (non-periodic) chunk -- see `run_chunk`'s own docstring and
`investigations/verify_chunk_momentum_periodic_limit.py` for why, and for the periodic-limit
check that IS the meaningful validation here.
"""
import numpy as onp
import jax
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from . import driver, forcesplit, kernelsplit, hyperbolic
from .operators import gradient, apply_laplacian, apply_laplacian_open_xyz

__all__ = ["fine_range_to_coarse_idx", "fine_single_to_coarse_idx", "chunked_ghost_density",
          "run_chunk"]


def fine_range_to_coarse_idx(lo_fine, hi_fine, ghost_factor, res_ghost):
    """Maps a FINE-grid global index range [lo_fine, hi_fine) (may be negative/>=res, periodic)
    onto the coarser ghost mesh's own index array of the SAME length, via nearest-cell
    (integer-divide) lookup. `ghost_factor=1` reduces exactly to a plain periodic-wrap lookup."""
    fine_idx = onp.arange(lo_fine, hi_fine)
    ghost_idx = (fine_idx // ghost_factor) % res_ghost
    return jnp.asarray(ghost_idx)


def fine_single_to_coarse_idx(fine_idx_wrapped, ghost_factor, res_ghost):
    return int(fine_idx_wrapped // ghost_factor) % res_ghost


def chunked_ghost_density(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid, res_super,
                          boxsize_super, n_chunks_ghost, dtype=jnp.float64, chunk_size=None):
    """Computes the ghost mesh's own 2LPT-predicted density in `n_chunks_ghost` slices, to avoid
    materializing the full (n_part_full, 3) position sum (`q + D*gp + E*gm`) in one shot before
    `scatter()`'s own `chunk_size` ever gets a chance to help. Accumulates via `scatter()`'s
    UNNORMALIZED (`weight=`) code path (verified additive/linear in weight to ~1e-15 relative,
    project history) -- one call per chunk, normalizing ONCE at the end.

    A plain Python `for` loop, deliberately NOT `jax.lax.scan`: the scan rewrite was tried and
    found to make FORWARD-pass memory measurably WORSE at production scale (an extra mesh-sized
    ping-pong buffer XLA could not donate away), despite being numerically identical and
    correctly reducing backward-pass residual retention in isolation -- see
    `investigations/verify_chunked_ghost_density_scan.py` and RESULTS.md for the full account.
    Do not re-attempt scan for this function without re-verifying the forward-pass memory cost at
    the target `res_super` first.
    """
    n_part_full = q_full_flat.shape[0]
    assert n_part_full % n_chunks_ghost == 0, \
        f"n_chunks_ghost={n_chunks_ghost} must evenly divide n_part_full={n_part_full}"
    chunk_n = n_part_full // n_chunks_ghost
    mesh_accum = jnp.zeros((res_super,) * 3, dtype=dtype)
    w = jnp.ones((chunk_n, 1), dtype=dtype)
    for c in range(n_chunks_ghost):
        sl = slice(c * chunk_n, (c + 1) * chunk_n)
        x_2lpt_chunk = (q_full_flat[sl]
                       + D_mid * gp_full_flat[sl] + E_mid * gm_full_flat[sl])
        mesh_accum = scatter(mesh_accum, x_2lpt_chunk, chunk_n, res_super, boxsize_super,
                             dtype_num=64, worder=2, weight=w, chunk_size=chunk_size)
    rhomean = n_part_full / res_super ** 3
    return mesh_accum / rhomean - 1.0


def run_chunk(
    cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
    q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
    res_local, boxsize_local, dx_local,
    res_ghost, boxsize_ghost, dx_ghost,
    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
    a_ini, a_end, n_p, cs=1.0,
    shell_width=10, chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
    apply_correction=True, warm_start_predictor="growth_scaled",
    warmstart_step0=1000, warmstart_per_step=0,
    apply_zero_mode_projection=True, m_substep_multiplier=1, m_extra_time_multiplier=1,
    use_checkpoint=True, return_last_force=False,
):
    """One chunk's own full BullFrog dynamics: open boundary + buffer + particle-inflow BC,
    ghost source on a (possibly coarser) decoupled mesh, every step wrapped in `jax.checkpoint`
    when `use_checkpoint=True` (set `False` to reproduce the plain eager forward pass exactly,
    for regression verification). Defaults are this project's own current RECOMMENDED settings
    for new, accuracy-sensitive production work (`apply_correction=True`,
    `warm_start_predictor="growth_scaled"`), not "off" placeholders -- this is the canonical
    entry point, not a diagnostic scratch function.

    Ghost-mesh-decoupling and same-resolution ghosts are both supported by the same code path:
    pass `res_ghost=res_local, boxsize_ghost=boxsize_local, dx_ghost=dx_local` (`ghost_factor=1`)
    for a same-resolution ghost mesh -- `fine_range_to_coarse_idx` reduces exactly to a plain
    periodic-wrap index lookup in that case.

    `return_last_force=True` additionally returns the last executed step's own per-particle
    `A_mid` as a 5th element -- a pure diagnostic hook (default `False` preserves the plain
    4-tuple return). NOTE: for a genuinely open (non-periodic) chunk, `A_mid`'s own mean is NOT
    expected to vanish (unlike `kernelsplit.assert_momentum_conserved`'s periodic-box criterion)
    -- it is the real, physical net tidal pull this chunk's own boundary imports from outside it.
    See `investigations/verify_chunk_momentum_periodic_limit.py` for the periodic-limit check
    that IS the meaningful validation of this architecture's own force computation.
    """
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
    x0, pi0 = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    shape_local = (res_local,) * 3
    kernel_local = driver.precompute_poisson_kernel(shape_local, boxsize_local, dtype_num=64)
    kernel_ghost = driver.precompute_poisson_kernel((res_ghost,) * 3, boxsize_ghost, dtype_num=64)
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x0, n_part_local, res_local, boxsize_local, dtype_num=64,
                     worder=2, chunk_size=chunk_size_local)
    phi0 = driver.fft_poisson_solve_precomputed(delta0, kernel_local).astype(dtype)
    phi_prev0 = phi0

    idx_x = fine_range_to_coarse_idx(lo_x, hi_x, ghost_factor, res_ghost)
    idx_y = fine_range_to_coarse_idx(lo_y, hi_y, ghost_factor, res_ghost)
    idx_z = fine_range_to_coarse_idx(lo_z, hi_z, ghost_factor, res_ghost)
    res_ghost_fine = res_ghost * ghost_factor
    idx_x_lo = fine_single_to_coarse_idx((lo_x - 1) % res_ghost_fine, ghost_factor, res_ghost)
    idx_x_hi = fine_single_to_coarse_idx(hi_x % res_ghost_fine, ghost_factor, res_ghost)
    idx_y_lo = fine_single_to_coarse_idx((lo_y - 1) % res_ghost_fine, ghost_factor, res_ghost)
    idx_y_hi = fine_single_to_coarse_idx(hi_y % res_ghost_fine, ghost_factor, res_ghost)
    idx_z_lo = fine_single_to_coarse_idx((lo_z - 1) % res_ghost_fine, ghost_factor, res_ghost)
    idx_z_hi = fine_single_to_coarse_idx(hi_z % res_ghost_fine, ghost_factor, res_ghost)

    if shell_width > 0:
        shell_lo = shell_width * dx_local
        shell_hi = (res_local - shell_width) * dx_local
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    def make_step(n):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
        deta_max = float(hyperbolic.max_stable_deta(dx_local, cs, safety=0.9))
        m_n_val = max(int(onp.round(d_etas[n] / deta_max)), 4)
        deta_n_val = d_etas[n] / m_n_val
        # m_substep_multiplier: holds elapsed time m_n_val*deta_n_val FIXED while refining the
        # discretization (tests numerical convergence at fixed duration). m_extra_time_multiplier:
        # scales m_n_val alone, genuinely extending relaxation time (tests whether the field would
        # relax further given more of it). Both default to 1 (exact no-op).
        m_n_val = m_n_val * m_substep_multiplier
        deta_n_val = deta_n_val / m_substep_multiplier
        m_n_val = m_n_val * m_extra_time_multiplier
        extra = warmstart_step0 if n == 0 else warmstart_per_step

        def step(x, pi, phi, phi_prev, gp_flat, gm_flat):
            phi_l, phi_prev_l = phi, phi_prev
            if warm_start_predictor == "growth_scaled":
                a_n = float(schedule["all_a"][n + 1])
                a_prev = float(schedule["all_a"][n])
                gscale = forcesplit.growth_D(cosmo, a_n) / forcesplit.growth_D(cosmo, a_prev)
                phi_l = phi_l * gscale
                phi_prev_l = phi_prev_l * gscale
            elif warm_start_predictor is not None:
                raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

            x_mid = x + ddrift1_n * pi
            mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
            delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                                   dtype_num=64, worder=2, chunk_size=chunk_size_local)

            if n_chunks_ghost > 1:
                # Nested jax.checkpoint around JUST this sub-computation: recompute instead of
                # retain, specifically for backward -- see chunked_ghost_density's own docstring
                # and RESULTS.md for the full memory-wall account this addresses (and its limits).
                def _ghost_density_fn(q_, gp_, gm_, D_, E_):
                    return chunked_ghost_density(q_, gp_, gm_, D_, E_, res_ghost, boxsize_ghost,
                                                 n_chunks_ghost, dtype=dtype,
                                                 chunk_size=chunk_size_ghost)
                delta_2lpt_ghost = jax.checkpoint(_ghost_density_fn)(q_ghost_flat, gp_flat,
                                                                     gm_flat, D_mid, E_mid)
            else:
                x_2lpt_ghost_full = q_ghost_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_flat, gm_flat)
                mesh0_ghost = jnp.zeros((res_ghost,) * 3, dtype=dtype)
                delta_2lpt_ghost = scatter(mesh0_ghost, x_2lpt_ghost_full, n_part_ghost_full,
                                          res_ghost, boxsize_ghost, dtype_num=64, worder=2,
                                          chunk_size=chunk_size_ghost)
            phi_for_ghosts = driver.fft_poisson_solve_precomputed(delta_2lpt_ghost, kernel_ghost)
            ghosts = {
                "x_lo": phi_for_ghosts[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_for_ghosts[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
            }

            delta_res_frozen = (delta_actual - jnp.mean(delta_actual)) if apply_zero_mode_projection \
                else delta_actual

            def substep_body(carry, _):
                phi_c, phi_prev_c = carry
                lphi = apply_laplacian_open_xyz(phi_c, dx_local, ghosts)
                num = (2.0 * phi_c - (1.0 - 0.5 * tau * deta_n_val) * phi_prev_c
                      + cs ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
                phi_next = num / (1.0 + 0.5 * tau * deta_n_val)
                return (phi_next, phi_c), None

            phi_ws, phi_prev_ws = phi_l, phi_prev_l
            if extra > 0:
                (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi_l, phi_prev_l), None,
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

            return x1, pi1, phi_c, phi_prev_c, A_mid
        return jax.checkpoint(step) if use_checkpoint else step

    x, pi, phi, phi_prev = x0, pi0, phi0, phi_prev0
    A_mid_last = None
    for n in range(n_p):
        step_fn = make_step(n)
        x, pi, phi, phi_prev, A_mid_last = step_fn(x, pi, phi, phi_prev, gp_ghost_flat, gm_ghost_flat)

    if return_last_force:
        return x.reshape(-1, 3), n_part_local, boxsize_local, res_local, A_mid_last
    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
