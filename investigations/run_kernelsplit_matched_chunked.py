"""Chunk_size-threaded duplicate of `driver.run_kernelsplit_matched` (this session, testing
whether reviving the range-based split closes some of the pmwd speed gap found in the twenty-
eighth session). Identical to the original except `chunk_size` is threaded into every scatter/
gather call, via `kernelsplit_chunked.py`'s already-verified chunked functions -- needed because
neither `kernelsplit.long_range_force_matched` nor `kernelsplit.short_range_acceleration` exposes
`chunk_size`, and at res_pm=512 (134M particles) unchunked gather reproducibly OOMs a 40GB A100
(same mechanism as `run_no_split_chunked.py`'s own documented motivation).

Duplicated rather than editing `hyppm/driver.py` directly, per this project's own established
convention. Verify against `driver.run_kernelsplit_matched` at a small resolution before trusting
this (see `verify_run_kernelsplit_matched_chunked.py`).
"""
import gc

import jax
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import driver, hyperbolic, kernelsplit
from kernelsplit_chunked import long_range_force_matched_chunked, short_range_acceleration_chunked


def run_kernelsplit_matched_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini,
                                    a_end, n_bullfrog_steps, mu, cs=1.0, tau=None, n_sub=64,
                                    safety=0.9, dtype_num=64, worder=2, collect_all=False,
                                    check_momentum=True, chunk_size=None):
    """Identical to `driver.run_kernelsplit_matched` (copied verbatim -- if that function changes,
    re-sync this by diff), with `chunk_size` threaded into every scatter/gather call."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, mu))
    deta = float(hyperbolic.max_stable_deta(dx, cs, safety=safety))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)
    # q/grad_phi_ini/grad_inv_mu2 (each ~3.2GB at res_pm=512, 134M particles) are ONLY needed for
    # this one initial_state() call, but as function PARAMETERS they'd otherwise stay GPU-resident
    # for the entire n_bullfrog_steps loop -- explicitly freeing them here (found this session:
    # without this, the loop OOMs later on a plain elementwise combine, `pi1 = alpha_n*pi +
    # beta_n*A_mid`, needing a fresh 3GB with no headroom left after 6 unnecessarily-retained
    # 3.2GB arrays). Not needed in the ORIGINAL `driver.run_kernelsplit_matched` this duplicates,
    # since that was only ever validated at RES=256 (16.7M particles, ~400MB/array), where this
    # margin never mattered.
    del q, grad_phi_ini, grad_inv_mu2
    gc.collect()
    jax.clear_caches()

    shape = (res_pm,) * 3
    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        del x
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                               worder=worder, chunk_size=chunk_size)

        A_long = long_range_force_matched_chunked(delta_actual, boxsize, dx, mu, x_mid, res_pm,
                                                   n_part_tot, dtype_num=dtype_num, worder=worder,
                                                   chunk_size=chunk_size)
        phi_short_new, phi_short_prev_new = kernelsplit.short_range_relaxation(
            phi_short, phi_short_prev, delta_actual, dx, deta, cs, tau, n_sub, mu=mu)
        del phi_short, phi_short_prev, delta_actual
        phi_short, phi_short_prev = phi_short_new, phi_short_prev_new
        A_short = short_range_acceleration_chunked(phi_short, x_mid, dx, boxsize, res_pm,
                                                    dtype_num=dtype_num, worder=worder,
                                                    chunk_size=chunk_size)
        A_mid = A_long + A_short
        del A_long, A_short

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_kernelsplit_matched_chunked, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        del pi, A_mid
        x1 = x_mid + ddrift2_n * pi1
        del x_mid
        x, pi = x1, pi1
        gc.collect()

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out
