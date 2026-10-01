"""A byte-for-byte copy of `abacus_realphase_wholebox_vs_abacus_res768.run_no_split_lowmem_
fp32safe`, with ONE addition: `phi_force = phi + c1*delta_actual + c2*apply_laplacian(delta_actual,
dx)` inserted before `kick_drift_batched`, matching `driver.run_no_split`'s own `apply_correction`
formula exactly (`c0` pinned at 1.0) -- except `(c1, c2)` are passed in EXPLICITLY here rather than
sourced from `kernelsplit.refit_composite_ratio`'s own T3d-spectral-reference target, so this can
run the pair-force-retargeted fit from `pm_pair_force_fit_composite_ratio.py` instead.

No `hyppm/` or `abacus_realphase_wholebox_vs_abacus_res768.py` files touched -- this project's own
established convention (dozens of investigation scripts treat that module's own output as a
stable, unmodified baseline reference; adding a correction hook there would risk exactly the kind
of silent behavior change CLAUDE.md already warns about for `driver.run_no_split`'s own
`apply_correction` default).
"""
import gc

import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from hyppm.operators import apply_laplacian

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, kick_drift_batched


def run_no_split_lowmem_fp32safe_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize,
                                           res_pm, a_ini, a_end, n_bullfrog_steps, c1, c2,
                                           cs=1.0, tau=None, safety=0.9, dtype_num=32, worder=2,
                                           check_momentum=True, batch_size=None,
                                           subcycle_unroll=1):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot
    print(f"    [pairforce-corrected] batch_size={batch_size} ({n_part_tot/batch_size:.1f} "
         f"batches), c1={c1:.6e}, c2={c2:.6e}", flush=True)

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
                                                    cs, tau, m_n[n], unroll=subcycle_unroll)

        phi_force = phi + c1 * delta_actual + c2 * apply_laplacian(delta_actual, dx)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio = kick_drift_batched(phi_force, x_mid, pi, dx, boxsize, res_pm,
                                                      dtype_num, worder, batch_size,
                                                      alpha_n, beta_n, ddrift2_n,
                                                      compute_momentum_stats=compute_stats)
        del phi_force
        if compute_stats:
            # Same functional form as `driver.run_no_split`'s own T3d-targeted correction (just
            # different c1/c2 values) -- delta_actual and its Laplacian are both symmetric,
            # translation-invariant fields, so the usual momentum-conservation argument transfers
            # unchanged; assert it, don't just warn.
            assert momentum_ratio < 1e-6, (
                f"momentum not conserved (pairforce-corrected, step 0): "
                f"|mean(A)|/RMS(A) = {momentum_ratio:.3e} >= tol 1e-6")
            print(f"    [pairforce-corrected] momentum check passed: ratio={momentum_ratio:.3e}",
                 flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
