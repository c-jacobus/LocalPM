"""Chunk_size-based memory reduction for `driver.run_no_split`'s dynamics, needed because the
res_super=512 monolithic reference (134M particles) reproducibly exhausts a 40GB A100 on this
node -- confirmed to be genuine cumulative memory, not allocator fragmentation, by trying three
XLA allocator configurations (default, preallocate+platform-fraction, and the platform allocator)
and watching `nvidia-smi` climb steadily to the 40GB ceiling each time before failing, progressively
later in the pipeline each time (inside `initial_state`, then inside the BullFrog loop's first
`scatter`, then inside `short_range_acceleration`'s `gather`) -- never a fragmentation-style early
failure with memory to spare. This cluster only offers 40GB A100s (no larger single-GPU option
existed for the original twenty-second-session wall either, which needed 46-80GB elsewhere); using
multiple GPUs to shard this ONE computation would violate this project's own "no multi-GPU"
non-negotiable, so the fix has to reduce this computation's OWN peak memory instead.

DISCO-DJ's own `scatter`/`gather` wrappers already expose a `chunk_size` parameter ("scatter/gather
in chunks of this size. If None: all at once") implemented via `jax.lax.scan` over particle chunks
(verified by reading `scatter_or_gather_core` in DISCO-DJ's source) -- a pure memory/latency
batching knob, mathematically identical up to floating-point summation order (the same
~1e-13-level reordering noise this project has already measured and accepted elsewhere, e.g.
RESULTS.md's checkpointed-vs-original A/B test in the twenty-first session). This module duplicates
`driver.run_no_split` and `kernelsplit.short_range_acceleration` VERBATIM except for threading a
`chunk_size` argument through their scatter/gather calls -- not editing hyppm/driver.py or
hyppm/kernelsplit.py (both validated, widely-relied-on core modules), per this project's own
established convention of duplicating into investigations/ for a new experimental need (e.g.
`multi_chunk_seed_scan.py` duplicating `build_super_box` rather than touching
`buffer_width_test.py`).

Correctness MUST be checked before trusting this for anything -- see
`verify_run_no_split_chunked.py`: at a resolution where the un-chunked path fits easily,
`run_no_split_chunked(..., chunk_size=K)` must match `driver.run_no_split(...)` to near machine
precision for several K.
"""
import numpy as onp
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import hyperbolic, kernelsplit
from hyppm.operators import gradient
from hyppm.driver import (
    bullfrog_schedule, subcycle_counts, conformal_time_increments, initial_state,
    fft_poisson_solve, field_subcycle,
)


def short_range_acceleration_chunked(phi_short, pos, dx, boxsize, res, dtype_num=64, worder=2,
                                     chunk_size=None):
    """Identical to `kernelsplit.short_range_acceleration`, with `chunk_size` threaded into `gather`."""
    dim = phi_short.ndim
    n_part_tot = pos.shape[0]
    acc_grid = [-gradient(phi_short, dx, axis=ax) for ax in range(dim)]
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
        for ax in range(dim)
    ], axis=-1)


def run_no_split_chunked(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                         n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                         dtype_num=64, worder=2, collect_all=False, check_momentum=True,
                         n_sub_override=None, chunk_size=None):
    """Identical to `driver.run_no_split` (copied verbatim -- if that function changes, re-sync
    this by diff, not by re-deriving), with `chunk_size` threaded into every scatter/gather call:
    the two `scatter` calls building delta0/delta_actual, and `short_range_acceleration`'s `gather`.
    """
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    if n_sub_override is None:
        m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    else:
        d_etas = conformal_time_increments(cosmo, schedule["all_a"])
        m_n = [int(n_sub_override)] * n_bullfrog_steps
        deta_n = onp.asarray(d_etas) / n_sub_override

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                     chunk_size=chunk_size)
    phi = fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    history = [] if collect_all else None

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                               worder=worder, chunk_size=chunk_size)

        phi, phi_prev = field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])

        A_mid = short_range_acceleration_chunked(phi, x_mid, dx, boxsize, res_pm,
                                                 dtype_num=dtype_num, worder=worder,
                                                 chunk_size=chunk_size)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split_chunked, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

        if collect_all:
            history.append({"a": float(schedule["all_a"][n + 1]), "pos": x, "pi": pi})

    out = {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
    if collect_all:
        out["history"] = history
    return out
