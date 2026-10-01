"""A6 -- production driver wiring `two_tier_stencil.short_range_force_two_tier` into the same
additive-to-`acc` design `stencil_pm_driver.py` already validated for the dense (ungated) stencil.
Non-collapse-gated cost-reduction baseline (dense w=2 + subsampled weighted shell to w=6),
mirroring `stencil_pm_driver.py`'s own structure exactly -- only the force call differs.
"""
import gc

import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import gather

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, _dynamic_update_slice0,
)
from short_range_lagrangian import NUMERICAL_FLOOR
from two_tier_stencil import short_range_force_two_tier


def kick_drift_batched_with_two_tier(phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder,
                                     batch_size, alpha_n, beta_n, ddrift2_n, res_particle, dx_mesh,
                                     r_arr_ext, delta_f_ext, w_dense, w_shell, stride,
                                     numerical_floor, compute_momentum_stats=False):
    dim = phi.ndim
    n = x_mid.shape[0]
    acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(dim)]

    x_mid_grid = x_mid.reshape(res_particle, res_particle, res_particle, 3)
    F_short_grid, n_used, n_full = short_range_force_two_tier(
        x_mid_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, w_dense=w_dense, w_shell=w_shell,
        stride=stride, eps=numerical_floor)
    F_short_flat = F_short_grid.reshape(-1, 3)
    del x_mid_grid, F_short_grid

    sum_A = jnp.zeros((dim,), dtype=jnp.float64)
    sum_A2 = jnp.zeros((), dtype=jnp.float64)
    for lo in range(0, n, batch_size):
        hi = min(lo + batch_size, n)
        x_mid_b = x_mid[lo:hi]
        pi_b = pi[lo:hi]
        acc_b = jnp.stack([
            gather(acc_grid[ax], x_mid_b, n_part_tot=hi - lo, res=res_pm, boxsize=boxsize,
                  dtype_num=dtype_num, worder=worder, chunk_size=None)
            for ax in range(dim)
        ], axis=-1)
        acc_b = acc_b + F_short_flat[lo:hi]
        pi1_b = alpha_n * pi_b + beta_n * acc_b
        x1_b = x_mid_b + ddrift2_n * pi1_b
        if compute_momentum_stats:
            sum_A = sum_A + jnp.sum(acc_b.astype(jnp.float64), axis=0)
            sum_A2 = sum_A2 + jnp.sum(acc_b.astype(jnp.float64) ** 2)
        pi = _dynamic_update_slice0(pi, pi1_b, lo)
        x_mid = _dynamic_update_slice0(x_mid, x1_b, lo)
        del acc_b, pi1_b, x1_b, x_mid_b, pi_b
        jax.block_until_ready((x_mid, pi))
    momentum_ratio = None
    if compute_momentum_stats:
        mean_A = sum_A / n
        rms_A = jnp.sqrt(sum_A2 / (n * dim))
        momentum_ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    return x_mid, pi, momentum_ratio, int(n_used), int(n_full)


def run_no_split_two_tier(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize, res_pm,
                          res_particle, a_ini, a_end, n_bullfrog_steps, w_dense, w_shell, stride,
                          r_arr_ext, delta_f_ext, numerical_floor=NUMERICAL_FLOOR, cs=1.0,
                          tau=None, safety=0.9, dtype_num=32, worder=2, check_momentum=True,
                          batch_size=None, verbose=True):
    dx = boxsize / res_pm
    dx_mesh = dx
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    assert n_part_tot == res_particle ** 3
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot
    if verbose:
        print(f"    [two_tier] w_dense={w_dense}, w_shell={w_shell}, stride={stride}, "
             f"batch_size={batch_size} ({n_part_tot/batch_size:.1f} batches)", flush=True)

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    delta0 = scatter_batched(x, n_part_tot, res_pm, boxsize, dtype_num, worder, batch_size)
    phi = hyppm_driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x
        delta_actual = scatter_batched(x_mid, n_part_tot, res_pm, boxsize, dtype_num, worder,
                                       batch_size)
        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=1)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio, n_used, n_full = kick_drift_batched_with_two_tier(
            phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder, batch_size,
            alpha_n, beta_n, ddrift2_n, res_particle, dx_mesh, r_arr_ext, delta_f_ext,
            w_dense, w_shell, stride, numerical_floor, compute_momentum_stats=compute_stats)
        if compute_stats:
            assert momentum_ratio < 1e-6, (
                f"momentum not conserved (two-tier driver, step 0): "
                f"|mean(A)|/RMS(A) = {momentum_ratio:.3e} >= tol 1e-6")
            if verbose:
                print(f"    [two_tier] combined momentum check passed: ratio={momentum_ratio:.3e}, "
                     f"n_offsets_used={n_used}/{n_full}", flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        if verbose:
            print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
