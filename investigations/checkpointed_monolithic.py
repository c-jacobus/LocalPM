"""jax.checkpoint version of driver.run_no_split (RESULTS.md, twenty-first session, task 4
follow-up), mirroring checkpointed_buffered_subbox.py's fix for the same reason: reverse-mode AD
through the plain-Python outer BullFrog loop must otherwise retain all n_bullfrog_steps' worth of
full-resolution residuals simultaneously. Simpler than the tiled/buffered case: no ghost/ 2LPT
source computation, and the inner m-substep loop is already `jax.lax.scan`-based
(`driver.field_subcycle`) rather than a plain Python loop, so only the OUTER per-BullFrog-step
body needs checkpointing. Math is IDENTICAL to `driver.run_no_split` (verified against it before
being trusted for any gradient)."""
import jax
import jax.numpy as jnp

from hyppm import driver, kernelsplit
from discodj.core.scatter_and_gather import scatter


def run_no_split_checkpointed(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                              n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                              dtype_num=64, worder=2, use_checkpoint=True):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(driver.hyperbolic.critical_damping(cs, k_split_hint))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)

    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    def make_step(n):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        m_n_val = int(m_n[n]); deta_n_val = float(deta_n[n])

        def step(x, pi, phi, phi_prev):
            x_mid = x + ddrift1_n * pi
            mesh0_ = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

            phi_c, phi_prev_c = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n_val, cs, tau, m_n_val)

            A_mid = kernelsplit.short_range_acceleration(phi_c, x_mid, dx, boxsize, res_pm,
                                                         dtype_num=dtype_num, worder=worder)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return x1, pi1, phi_c, phi_prev_c
        return jax.checkpoint(step) if use_checkpoint else step

    for n in range(n_bullfrog_steps):
        step_fn = make_step(n)
        x, pi, phi, phi_prev = step_fn(x, pi, phi, phi_prev)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
