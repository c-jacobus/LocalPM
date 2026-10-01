"""Byte-for-byte copy of `abacus_realphase_wholebox_vs_abacus_res768.run_no_split_lowmem_fp32safe`,
with ONE change: the per-step density SOURCE (`delta0`, `delta_actual`) uses
`interlacing_deposit.interlaced_scatter_batched` instead of plain `scatter_batched` -- two
staggered CIC deposits combined to cancel the leading aliasing image (see that module's own
docstring for the verified mechanism). The final analysis/comparison deposit (done by the CALLER,
outside this function, exactly as for every other driver in this project) is left as plain CIC,
matching this project's own established comparison methodology -- only the DYNAMICAL force source
changes here, not the accuracy-measurement convention.
"""
import gc
import time

import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit

from abacus_realphase_wholebox_vs_abacus_res768 import kick_drift_batched
from interlacing_deposit import interlaced_scatter_batched


def run_no_split_lowmem_fp32safe_interlaced(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize,
                                            res_pm, a_ini, a_end, n_bullfrog_steps, cs=1.0,
                                            tau=None, safety=0.9, dtype_num=32, worder=2,
                                            check_momentum=True, batch_size=None,
                                            subcycle_unroll=1):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot
    print(f"    [interlaced] batch_size={batch_size} ({n_part_tot/batch_size:.1f} batches)",
         flush=True)

    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del q, grad_phi_ini, grad_inv_mu2_scalar
    gc.collect()

    delta0 = interlaced_scatter_batched(x, n_part_tot, res_pm, boxsize, dtype_num, worder,
                                        batch_size)
    phi = hyppm_driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi
    del delta0
    gc.collect()

    for n in range(n_bullfrog_steps):
        t_step0 = time.time()
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        x_mid = x + ddrift1_n * pi
        del x
        delta_actual = interlaced_scatter_batched(x_mid, n_part_tot, res_pm, boxsize, dtype_num,
                                                  worder, batch_size)

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=subcycle_unroll)
        del delta_actual

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio = kick_drift_batched(phi, x_mid, pi, dx, boxsize, res_pm,
                                                      dtype_num, worder, batch_size,
                                                      alpha_n, beta_n, ddrift2_n,
                                                      compute_momentum_stats=compute_stats)
        if compute_stats:
            tag = "OK" if momentum_ratio < 1e-6 else "WARNING"
            print(f"    [interlaced] momentum ratio={momentum_ratio:.3e} ({tag})", flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]} "
             f"({time.time()-t_step0:.1f}s)", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
