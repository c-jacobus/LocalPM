"""MOVING_MESH_IMPLEMENTATION.md, Item 0 (prerequisite): convert `driver.run_no_split`'s outer
BullFrog loop from a Python `for` (unrolled at trace time) to `jax.lax.scan`, so a JIT-compiled call
no longer materializes `n_bullfrog_steps` copies of every mesh-shaped intermediate. This is what
made `res_pm=768` need ~90GB (per the brief's own §5.3/§9 diagnosis, matching this project's own
earlier, now-superseded "profile_res768_memory.py" investigation).

The real engineering obstacle: `field_subcycle`'s own INNER scan length `m` (the CFL-bound
substep count) varies per BullFrog step, but `jax.lax.scan`'s scanned function is traced ONCE and
reused at every outer iteration -- it cannot have a per-iteration-varying inner scan length. Fixed
by padding every step's own inner substep count to `m_max = max(m_n)` and masking the CARRY UPDATE
(not the physics) for the padding entries: `phi_out = where(active, phi_next, phi)`. This is exactly
equivalent to the original variable-length loop -- for the first `m_n[n]` inner iterations the
computation is bit-identical to before (same recursion, same deta, same starting state); the
remaining `m_max - m_n[n]` iterations are true no-ops (output = input unchanged), exactly matching
"the loop would already have returned by this point" in the original code. Note this pads COMPUTE,
not memory -- a real, honestly-reported cost tradeoff (extra substeps run and immediately discarded
via the mask) traded for the memory win, not a free lunch. Measured directly: 1.899x more substeps
at the fiducial RES_PM=192 config (`m_n=[967,561,444,385,354,344]`, `m_max=967`).

Second real issue, caught only once actually JIT-wrapping this for the memory measurement (matching
`run_no_split_jitted.py`'s own already-documented reason `driver.run_no_split` can't just be
`jax.jit`-wrapped directly): `cosmo` is a non-pytree DISCO-DJ object, and `bullfrog_schedule`/
`subcycle_counts` internally call jitted DISCO-DJ cosmology-interpolation functions -- if these are
called INSIDE the traced function body (as the first, naive version of this file did), their
OUTPUTS become tracers (even though their own inputs don't depend on the jit's traced arguments),
and a later `float(...)` extraction on them raises `TracerArrayConversionError`. Fixed exactly as
`run_no_split_jitted.py` already established: compute schedule/`m_n`/`deta_n`/`active_mask_2d`
OUTSIDE any jit boundary, extract every per-step scalar to a plain Python float/int (hashable
tuples), and cache the compiled inner loop via `functools.lru_cache` keyed on those static values.

Prototype-first per this project's own established convention: verified against `driver.run_no_split`
bit-for-bit before any promotion into `hyppm/driver.py` is considered.
"""
import functools
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import driver, hyperbolic, kernelsplit
from hyppm.operators import apply_laplacian


def field_subcycle_masked(phi, phi_prev, delta_res, dx, deta, cs, tau, active_mask, unroll=8):
    """Same physics as `driver.field_subcycle`, but the inner scan's own length is `active_mask`'s
    shape (fixed at `m_max` for every call) instead of a per-call-varying `m` -- the padding entries
    (`active=False`) leave `(phi, phi_prev)` EXACTLY unchanged via a `jnp.where` on the CARRY, not on
    the physics inputs, so this is an exact, not approximate, reduction to the original variable-
    length recursion for the first `m_n` TRUE entries."""
    delta_res_projected = delta_res - jnp.mean(delta_res)

    def body(carry, active):
        a, b = carry
        a_next, b_next = hyperbolic.step_no_projection(a, b, delta_res_projected, dx, deta, cs, tau)
        a_out = jnp.where(active, a_next, a)
        b_out = jnp.where(active, b_next, b)
        return (a_out, b_out), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), active_mask, unroll=unroll)
    return phi, phi_prev


@functools.lru_cache(maxsize=32)
def _build_jitted_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                            worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s,
                            apply_correction, unroll):
    """Mirrors `run_no_split_jitted._build_jitted_loop`'s own caching pattern exactly -- all
    schedule-derived values are plain Python scalars (the cache key) by the time this is called."""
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

        per_step_xs = (alpha_arr, beta_arr, ddrift1_arr, ddrift2_arr, deta_arr, active_mask_2d)
        (x, pi, phi, phi_prev), _ = jax.lax.scan(outer_body, (x, pi, phi, phi_prev), per_step_xs)
        return x, pi

    return jax.jit(full_loop)


def run_no_split_scan(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                      n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                      dtype_num=64, worder=2, n_sub_override=None, apply_correction=False, unroll=8):
    """`jax.lax.scan`-based reimplementation of `driver.run_no_split`'s outer BullFrog loop.
    `check_momentum`/`collect_all` are deliberately NOT supported here (scoped out for this
    prototype -- `collect_all` would need `ys` support in the outer scan, straightforward to add
    but not needed for the Item-0 memory gate this file exists to satisfy)."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = int(q.shape[0])

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))
    tau = float(tau)
    cs = float(cs)

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    if n_sub_override is None:
        m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    else:
        d_etas = driver.conformal_time_increments(cosmo, schedule["all_a"])
        m_n = [int(n_sub_override)] * n_bullfrog_steps
        deta_n = onp.asarray(d_etas) / n_sub_override

    m_n = tuple(int(m) for m in m_n)
    deta_n = tuple(float(d) for d in deta_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])
    print(f"  [run_no_split_scan] m_n={m_n}, m_max={max(m_n)}, "
         f"padded_total={n_bullfrog_steps*max(m_n)} vs sum(m_n)={sum(m_n)} "
         f"({(n_bullfrog_steps*max(m_n))/sum(m_n):.3f}x compute overhead)", flush=True)

    jitted_loop = _build_jitted_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                          dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s,
                                          ddrift2s, apply_correction, unroll)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi = jitted_loop(x0, pi0)
    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def verify_bit_identical(res_pm=192, boxsize=1000.0, n_p=6, seed=0):
    from discodj import DiscoDJ
    from hyppm.ic.local_2lpt import fft_2lpt
    from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=boxsize, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(res_pm, boxsize, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, boxsize)
    idx = onp.arange(res_pm) * (boxsize / res_pm)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)

    a_ini = 1.0 / (1.0 + Z_INIT_DEFAULT)
    k_split_hint = 2 * onp.pi / boxsize * 2

    t0 = time.time()
    out_orig = driver.run_no_split(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                   cs=1.0, k_split_hint=k_split_hint, check_momentum=False)
    print(f"original (unrolled) run: {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    out_scan = run_no_split_scan(dj_cosmo.cosmo, q, gpi, ginv, boxsize, res_pm, a_ini, 1.0, n_p,
                                 cs=1.0, k_split_hint=k_split_hint)
    jax.block_until_ready(out_scan["pos"])
    print(f"scan-based run: {time.time()-t0:.1f}s", flush=True)

    diff = float(jnp.max(jnp.abs(out_orig["pos"] - out_scan["pos"])))
    rel_diff = diff / float(jnp.max(jnp.abs(out_orig["pos"])) + 1e-300)
    print(f"max|pos_orig - pos_scan| = {diff:.3e}  (relative: {rel_diff:.3e})", flush=True)
    return diff, rel_diff


if __name__ == "__main__":
    verify_bit_identical()
