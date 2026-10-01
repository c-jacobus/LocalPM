"""Combines the two Item-0 fixes: `lax.scan` outer loop (`run_no_split_scan.py`) + coarse-solve-
and-prolongate initial condition (`coarse_initial_solve.py`) -- specifically to test whether this
closes the res_pm=768 memory wall's own REMAINING blocker (a one-time 3.38GiB cuFFT scratch buffer
for the initial full-resolution FFT-Poisson solve, the only thing left after the scan fix alone)."""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import driver, kernelsplit
from hyppm.operators import apply_laplacian

from run_no_split_scan import field_subcycle_masked
from coarse_initial_solve import coarse_solve_and_prolongate, block_average


@functools.lru_cache(maxsize=32)
def _build_jitted_scan_loop_coarseinit(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                       dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s,
                                       ddrift2s, unroll, coarse_factor):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3

    m_max = max(m_n)
    active_mask_2d = onp.zeros((n_bullfrog_steps, m_max), dtype=bool)
    for n in range(n_bullfrog_steps):
        active_mask_2d[n, :m_n[n]] = True
    active_mask_2d = jnp.asarray(active_mask_2d)

    deta_arr = jnp.asarray(deta_n, dtype=dtype)
    alpha_arr = jnp.asarray(alphas, dtype=dtype)
    beta_arr = jnp.asarray(betas, dtype=dtype)
    ddrift1_arr = jnp.asarray(ddrift1s, dtype=dtype)
    ddrift2_arr = jnp.asarray(ddrift2s, dtype=dtype)

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
        phi = coarse_solve_and_prolongate(delta0, boxsize, factor=coarse_factor).astype(dtype)
        phi_prev = phi

        def outer_body(carry, per_step):
            x, pi, phi, phi_prev = carry
            alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, active_mask_n = per_step

            x_mid = x + ddrift1_n * pi
            mesh0_ = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

            phi_next, phi_prev_next = field_subcycle_masked(phi, phi_prev, delta_actual, dx, deta_n_val,
                                                             cs, tau, active_mask_n, unroll=unroll)

            A_mid = kernelsplit.short_range_acceleration(phi_next, x_mid, dx, boxsize, res_pm,
                                                         dtype_num=dtype_num, worder=worder)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return (x1, pi1, phi_next, phi_prev_next), None

        per_step_xs = (alpha_arr, beta_arr, ddrift1_arr, ddrift2_arr, deta_arr, active_mask_2d)
        (x, pi, phi, phi_prev), _ = jax.lax.scan(outer_body, (x, pi, phi, phi_prev), per_step_xs)
        return x, pi

    return jax.jit(full_loop)


def run_no_split_scan_coarseinit(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                                 n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                                 dtype_num=64, worder=2, unroll=8, coarse_factor=2):
    from hyppm import hyperbolic
    dx = boxsize / res_pm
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

    jitted = _build_jitted_scan_loop_coarseinit(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx,
                                                cs, tau, dtype_num, worder, m_n, deta_n, alphas,
                                                betas, ddrift1s, ddrift2s, unroll, coarse_factor)
    x, pi = jitted(x0, pi0)
    return dict(pos=x, mom=pi)
