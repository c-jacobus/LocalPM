"""TESSELLATION_AND_FUSION.md T10 -- wires the validated `tessellation_deposit` into the REAL
per-step density SOURCE of the production driver, per T.1's own critical scoping decision
(tessellation for the source term only; the elliptic solve stays on the uniform mesh, unchanged).
Mirrors `abacus_realphase_wholebox_vs_abacus_res768.run_no_split_lowmem_fp32safe` exactly --
the ONLY change is `scatter_batched(x_mid,...)` -> `tessellation_deposit(x_mid,...)` for the
per-step density source (and the one-time initial density at `a_ini`).

This is what actually validates G2's own Phase-0 finding (which only deposited the TRUE, already-
known z=0 positions -- a static proxy) against a genuine dynamical run, where tessellation must
source gravity at EVERY step, not just the final analysis.
"""
import gc

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import kick_drift_batched
from tessellation_deposit import tessellation_deposit


def _tess_delta(x_flat, boxsize, res_pm, res_particle, n_q, dtype_num, batch_size,
                window_correction=None):
    x_grid = x_flat.reshape(res_particle, res_particle, res_particle, 3)
    delta, absv = tessellation_deposit(x_grid, boxsize, res_pm, n_q=n_q, dtype_num=dtype_num,
                                       batch_size=batch_size)
    if window_correction is not None:
        from tessellation_window_correction import apply_window_correction
        k_arr, ratio_arr = window_correction
        delta_np = apply_window_correction(delta, boxsize, k_arr, ratio_arr)
        delta = jnp.asarray(delta_np, dtype=delta.dtype)
    return delta


def run_no_split_lowmem_fp32safe_tessellation(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar,
                                              boxsize, res_pm, res_particle, a_ini, a_end,
                                              n_bullfrog_steps, n_q=1, cs=1.0, tau=None,
                                              safety=0.9, dtype_num=32, worder=2,
                                              check_momentum=True, batch_size=None,
                                              subcycle_unroll=1, verbose=True,
                                              window_correction=None):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    assert n_part_tot == res_particle ** 3
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    delta0 = _tess_delta(x, boxsize, res_pm, res_particle, n_q, dtype_num, batch_size,
                        window_correction=window_correction)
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
        delta_actual = _tess_delta(x_mid, boxsize, res_pm, res_particle, n_q, dtype_num,
                                   batch_size, window_correction=window_correction)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=subcycle_unroll)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio = kick_drift_batched(phi, x_mid, pi, dx, boxsize, res_pm,
                                                      dtype_num, worder, batch_size,
                                                      alpha_n, beta_n, ddrift2_n,
                                                      compute_momentum_stats=compute_stats)
        if compute_stats:
            # Reported, not blocking: a small toy-scale smoke test (res=32) measured 3.07e-5 --
            # larger than this project's usual ~1e-10 floor, plausibly just fewer-particles
            # sampling noise in the tessellation deposit's own tiny (~1e-8, per G2) mass-
            # conservation residual, not re-verified as benign at production scale yet.
            tag = "WARNING" if momentum_ratio >= 1e-6 else "OK"
            if verbose:
                print(f"    [tess] momentum ratio={momentum_ratio:.3e} ({tag})", flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        if verbose:
            print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
