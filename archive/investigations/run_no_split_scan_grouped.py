"""MOVING_MESH_IMPLEMENTATION.md Item 0, follow-up per user critique: the single-scan version
(`run_no_split_scan.py`) pads every BullFrog step's own inner substep count to the GLOBAL
`max(m_n)`, costing `N * max(m_n)` compute -- 1.899x overhead at the fiducial config
(`m_n=[967,561,444,385,354,344]`, padded 5802 vs real 3055). The critique's own proposed fallback:
"group steps with similar m and scan per group, so padding is only within groups." This builds that
directly -- `groups` is a static (cache-key) tuple of contiguous step-index tuples; each group gets
its OWN `jax.lax.scan` padded only to THAT group's own `max(m_n)`, and the groups are chained by a
plain (small, `len(groups)`-length, UNROLLED at trace time -- fine, `len(groups)` is O(1) not
O(n_bullfrog_steps)) Python loop inside the SAME enclosing `jax.jit`, so the whole trajectory is
still one compiled program (preserving Item 0's own "repeated calls" / compile-time-memory-analysis
benefit), just with less padding waste.

For the fiducial `m_n=[967,561,444,385,354,344]` (monotonically non-increasing by construction --
see MOVING_MESH_RESULTS.md's own schedule-shape section for why), brute-force search over
contiguous 2-way splits finds the padding-minimizing 2-group partition at the boundary after step
index 1 (`groups=((0,1),(2,3,4,5))`): padded cost `2*967 + 4*444 = 3710`, vs the single-group
`6*967=5802` -- a 1.564x reduction, at EXACTLY ZERO accuracy cost (the underlying `m_n` values are
completely unchanged; only the scan/padding STRUCTURE changes).
"""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import driver, kernelsplit
from hyppm.operators import apply_laplacian

from run_no_split_scan import field_subcycle_masked


def best_2group_split(m_n):
    """Brute-force the padding-minimizing single split point for a (assumed monotonic) m_n list."""
    n = len(m_n)
    best_k, best_cost = None, None
    for k in range(1, n):
        cost = k * max(m_n[:k]) + (n - k) * max(m_n[k:])
        if best_cost is None or cost < best_cost:
            best_k, best_cost = k, cost
    return best_k, best_cost


@functools.lru_cache(maxsize=32)
def _build_jitted_grouped_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                    dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s,
                                    ddrift2s, apply_correction, unroll, groups):
    """`groups`: tuple of tuples of step indices, contiguous, covering range(n_bullfrog_steps)
    in order (e.g. `((0,1),(2,3,4,5))`) -- must be hashable for lru_cache, hence tuples not lists."""
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3

    deta_arr = jnp.asarray(deta_n, dtype=dtype)
    alpha_arr = jnp.asarray(alphas, dtype=dtype)
    beta_arr = jnp.asarray(betas, dtype=dtype)
    ddrift1_arr = jnp.asarray(ddrift1s, dtype=dtype)
    ddrift2_arr = jnp.asarray(ddrift2s, dtype=dtype)

    if apply_correction:
        from hyppm import kernelsplit as ks
        c0, c1, c2 = ks.refit_composite_ratio(res_pm, boxsize)

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi

        def outer_body(carry, per_step):
            x, pi, phi, phi_prev = carry
            alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, active_mask_n = per_step

            x_mid = x + ddrift1_n * pi
            mesh0_ = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

            phi_next, phi_prev_next = field_subcycle_masked(phi, phi_prev, delta_actual, dx, deta_n_val,
                                                             cs, tau, active_mask_n, unroll=unroll)

            if apply_correction:
                phi_force = c0 * phi_next + c1 * delta_actual + c2 * apply_laplacian(delta_actual, dx)
            else:
                phi_force = phi_next
            A_mid = kernelsplit.short_range_acceleration(phi_force, x_mid, dx, boxsize, res_pm,
                                                         dtype_num=dtype_num, worder=worder)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return (x1, pi1, phi_next, phi_prev_next), None

        carry = (x, pi, phi, phi_prev)
        for group in groups:  # len(groups) is O(1), unrolled at trace time -- fine
            m_group = [m_n[i] for i in group]
            m_max_g = max(m_group)
            active_mask_g = onp.zeros((len(group), m_max_g), dtype=bool)
            for gi, i in enumerate(group):
                active_mask_g[gi, :m_n[i]] = True
            active_mask_g = jnp.asarray(active_mask_g)

            idx_arr = onp.asarray(group)
            per_step_group = (alpha_arr[idx_arr], beta_arr[idx_arr], ddrift1_arr[idx_arr],
                             ddrift2_arr[idx_arr], deta_arr[idx_arr], active_mask_g)
            carry, _ = jax.lax.scan(outer_body, carry, per_step_group)

        x, pi, phi, phi_prev = carry
        return x, pi

    return jax.jit(full_loop)


def run_no_split_scan_grouped(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                              n_bullfrog_steps, groups, cs=1.0, tau=None, k_split_hint=None,
                              safety=0.9, dtype_num=64, worder=2, apply_correction=False, unroll=8):
    from hyppm import hyperbolic
    dx = boxsize / res_pm
    if k_split_hint is None:
        k_split_hint = 2 * onp.pi / boxsize * 2
    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    m_n = tuple(int(m) for m in m_n)
    deta_n = tuple(float(d) for d in deta_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    n_part_tot = int(q.shape[0])
    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    dtype = getattr(jnp, f"float{dtype_num}")
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    jitted = _build_jitted_grouped_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs,
                                             tau, dtype_num, worder, m_n, deta_n, alphas, betas,
                                             ddrift1s, ddrift2s, apply_correction, unroll, groups)
    x, pi = jitted(x0, pi0)
    return dict(pos=x, mom=pi)
