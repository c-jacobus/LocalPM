"""A4 -- production driver, symmetric adhesion / velocity relaxation, QUARANTINED
(`investigations/` only, per the design brief's own explicit instruction -- `hyppm/` untouched).
Mirrors `stencil_pm_driver.py`'s own additive-to-`acc`-adjacent structure: the normal BullFrog
kick-drift proceeds UNCHANGED (long-range PM force only, no stencil), then `adhesion_dv` is
applied as an EXTRA, separate additive update to `pi1` using `s3(x_mid)` from the CURRENT step --
matching `adhesion.py`'s own momentum-exact construction exactly, just wired into the full
production loop instead of a toy grid.
"""
import gc

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import gather

from abacus_realphase_wholebox_vs_abacus_res768 import scatter_batched, _dynamic_update_slice0
from adhesion import compute_s3_grid, adhesion_dv


def run_no_split_adhesion(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize, res_pm,
                          res_particle, a_ini, a_end, n_bullfrog_steps, alpha, w_adhesion=1,
                          e1=0.3, e2=0.3, e3=0.3, cs=1.0, tau=None, safety=0.9, dtype_num=32,
                          worder=2, check_momentum=True, batch_size=None, verbose=True):
    dx = boxsize / res_pm
    dx_part = boxsize / res_particle
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    assert n_part_tot == res_particle ** 3
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot

    q_flat = q
    schedule = hyppm_driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps,
                                              dtype_num=dtype_num)
    m_n, deta_n = hyppm_driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]

    D_i = float(forcesplit.growth_D(cosmo, a_ini))
    x = (q + D_i * grad_phi_ini).astype(dtype)
    pi = grad_phi_ini.astype(dtype)
    del grad_phi_ini, grad_inv_mu2_scalar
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

        acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(3)]
        acc = jnp.stack([
            gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                  dtype_num=dtype_num, worder=worder, chunk_size=batch_size)
            for ax in range(3)
        ], axis=-1)
        del acc_grid  # 3 mesh-shaped (res_pm,)*3 arrays, no longer needed -- freeing before the
                     # (res_particle,)*3 deformation-tensor computation below avoided a real,
                     # narrow (512MiB) OOM at res_pm=768 this session (found by direct measurement,
                     # not preemptively guessed: this driver, unlike A2/A3, does no chunking at all).
        jax.block_until_ready(acc)
        gc.collect()
        pi1 = alpha_n * pi + beta_n * acc

        # A4's own extra, separate additive update -- momentum-exact regardless of what pi1 is,
        # per adhesion.py's own construction (symmetric g, antisymmetric velocity difference).
        pi1_grid = pi1.reshape(res_particle, res_particle, res_particle, 3)
        x_mid_grid = x_mid.reshape(res_particle, res_particle, res_particle, 3)
        q_grid = q_flat.reshape(res_particle, res_particle, res_particle, 3)
        s3_grid = compute_s3_grid(x_mid_grid.astype(dtype), q_grid.astype(dtype), dx_part,
                                  boxsize, e1=e1, e2=e2, e3=e3)
        dv_grid = adhesion_dv(pi1_grid, s3_grid, alpha, w=w_adhesion)
        pi1 = (pi1_grid + dv_grid).reshape(-1, 3)
        del pi1_grid, x_mid_grid, q_grid, s3_grid, dv_grid

        x1 = x_mid + ddrift2_n * pi1

        if n == 0 and check_momentum:
            mean_A = jnp.mean(pi1 - (alpha_n * pi), axis=0)  # not the standard check; report acc
            mean_acc = jnp.mean(acc, axis=0)
            rms_acc = jnp.sqrt(jnp.mean(acc ** 2))
            ratio = float(jnp.linalg.norm(mean_acc) / rms_acc)
            print(f"    [A4] long-range force momentum ratio={ratio:.3e} (OK if <1e-6)",
                 flush=True)

        del x_mid, pi, acc
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        if verbose:
            print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
