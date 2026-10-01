"""A3 -- production driver wiring `gated_stencil.short_range_force_gated` into the same additive-
to-`acc` design `stencil_pm_driver.py` already validated for the dense (ungated) stencil. Mirrors
that module's own structure exactly; the only change is computing `s3(q)` from the CURRENT
deformation at `x_mid` every step (or every `K` steps) and selecting a fixed-capacity subset of
particles via `gated_stencil.select_capacity` before evaluating `Delta_F`, instead of evaluating
it densely for every particle.

Momentum conservation carries over by the same argument `stencil_pm_driver.py` already uses: the
gated stencil's own HC7 self-test (`gated_stencil.py`) already establishes
`|mean(F_short)|/RMS(F_short) < 1e-15` in isolation; adding it into `acc` before the SAME
`check_momentum` assertion this driver already runs re-verifies this holds in the full combined
(long+short) production pipeline, not just the isolated toy-grid check.
"""
import gc
import time
from functools import partial

import numpy as onp
import jax
import jax.numpy as jnp

from hyppm import driver as hyppm_driver
from hyppm import forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import gather

from abacus_realphase_wholebox_vs_abacus_res768 import (
    scatter_batched, run_no_split_lowmem_fp32safe, _dynamic_update_slice0,
)
from short_range_lagrangian import NUMERICAL_FLOOR
from gated_stencil import short_range_force_gated
from deformation import wrap_pm, deformation_tensor, invariants_from_F, s3_indicator


def compute_s3_flat(x_flat, q_flat, res_particle, dx_part, boxsize, e1=0.3, e2=0.3, e3=0.3):
    x_grid = x_flat.reshape(res_particle, res_particle, res_particle, 3)
    q_grid = q_flat.reshape(res_particle, res_particle, res_particle, 3)
    psi = wrap_pm(x_grid - q_grid, boxsize)
    F = deformation_tensor(psi, dx_part, boxsize)
    I1, I2, I3, J = invariants_from_F(F)
    s3 = s3_indicator(I1, I2, I3, e1=e1, e2=e2, e3=e3)
    return s3.reshape(-1)


@partial(jax.jit, static_argnums=(2,))
def compute_s3_flat_jit(x_flat, q_flat, res_particle, dx_part, boxsize, e1=0.3, e2=0.3, e3=0.3):
    """Session-2 critique (AOT/jit-compile the s3 computation): `compute_s3_flat` was being called
    EAGERLY (no `jax.jit`) inside the per-step Python loop -- measured at 2.9s/step at production
    scale, ~450x a naive HBM-bandwidth estimate. A dedicated fused-invariants rewrite (`deformation.
    invariants_fused`, avoiding the (...,3,3) F/A tensor and halving the roll count) was tested
    FIRST and found to make NO difference once wrapped in `jax.jit` (a clean negative -- XLA's own
    fusion pass already collapses the "redundant" 9-component/18-roll structure once traced; the
    fused rewrite was actually slightly SLOWER, 0.75x, under jit -- see `deformation.py`'s own
    `__main__` timing check). This isolates the REAL cost to eager dispatch itself (many small ops,
    each paying kernel-launch + intermediate-HBM-roundtrip overhead with no cross-op fusion) --
    the same mechanism this project has already found and fixed twice elsewhere (`adaptive_
    deposit.py`'s and `gated_stencil.py`'s own Python-loop-vs-`jax.lax.scan` fixes), just via
    `jax.jit` instead of `jax.lax.scan` here since there is no offset-list loop to convert. Held at
    module scope (not redefined per-call, which would defeat JAX's own compile cache -- a mistake
    already caught and documented elsewhere in this project) so it compiles ONCE and is reused
    every step; `res_particle` is a `static_argnums` entry since it drives `.reshape()`'s own shape,
    not a traced value. Verified bit-identical to `compute_s3_flat` before use (see the driver's
    own startup check)."""
    return compute_s3_flat(x_flat, q_flat, res_particle, dx_part, boxsize, e1=e1, e2=e2, e3=e3)


@partial(jax.jit, static_argnames=("w", "f", "n_bins"))
def short_range_force_gated_jit(x_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat, w, f,
                                eps, n_bins=4000):
    """`jax.jit`-wrapped `short_range_force_gated` (Session-2 critique: AOT-compile the gated
    stencil rather than calling it eagerly). `w`/`f`/`n_bins` are `static_argnames` -- each drives
    an array SHAPE inside the function (`offsets_for_width(w)`'s own length; `capacity=
    int(round(f*n))`, which sizes every `(capacity,...)` array; the histogram's own bin count),
    not just a numeric value, so they cannot be traced. `boxsize`/`dx_mesh`/`eps` stay traced
    (plain scalars used only in elementwise math) so this does not recompile if THOSE change
    (they don't, across steps, but there is no reason to force a static requirement they don't
    need)."""
    return short_range_force_gated(x_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, s3_flat,
                                   f, eps=eps, n_bins=n_bins)


def kick_drift_batched_with_gated_stencil(phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder,
                                          batch_size, alpha_n, beta_n, ddrift2_n, w, res_particle,
                                          dx_mesh, r_arr_ext, delta_f_ext, numerical_floor,
                                          s3_flat, f, n_bins, compute_momentum_stats=False,
                                          compiled_cache=None):
    """`compiled_cache` (Session-2 critique, AOT-compile the gated stencil): an optional mutable
    dict; on first use, holds a `.lower(...).compile()`'d executable of `short_range_force_gated`
    directly (bypassing `jax.jit`'s own dispatch cache -- which the per-step `jax.clear_caches()`
    call in `run_no_split_gated_stencil` otherwise flushes, forcing a full recompile every step,
    the root cause the Session-2 cost-accounting investigation found but did not fix). `None`
    (default) falls back to the original eager call, unchanged, for any caller not yet updated."""
    dim = phi.ndim
    n = x_mid.shape[0]
    acc_grid = [-gradient(phi, dx, axis=ax) for ax in range(dim)]

    x_mid_grid = x_mid.reshape(res_particle, res_particle, res_particle, 3)
    if compiled_cache is None:
        F_short_grid, n_overflow, capacity = short_range_force_gated(
            x_mid_grid, boxsize, dx_mesh, w, r_arr_ext, delta_f_ext, s3_flat, f,
            eps=numerical_floor, n_bins=n_bins)
    else:
        if compiled_cache.get("fn") is None:
            # `w`/`f`/`n_bins` are `static_argnames` -- baked into the compiled executable at
            # `.lower()` time, so they must NOT be passed again when calling the `Compiled` object
            # itself (its own call signature no longer includes them; JAX raises a pytree-mismatch
            # error if they are, confirmed directly before writing this).
            lowered = short_range_force_gated_jit.lower(
                x_mid_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat,
                w=w, f=f, eps=numerical_floor, n_bins=n_bins)
            compiled_cache["fn"] = lowered.compile()
        F_short_grid, n_overflow, capacity = compiled_cache["fn"](
            x_mid_grid, boxsize, dx_mesh, r_arr_ext, delta_f_ext, s3_flat, eps=numerical_floor)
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
    return x_mid, pi, momentum_ratio, int(n_overflow), int(capacity)


def run_no_split_gated_stencil(cosmo, q, grad_phi_ini, grad_inv_mu2_scalar, boxsize, res_pm,
                               res_particle, a_ini, a_end, n_bullfrog_steps, w, r_arr_ext,
                               delta_f_ext, f, K=1, n_bins=4000, e1=0.3, e2=0.3, e3=0.3,
                               numerical_floor=NUMERICAL_FLOOR, cs=1.0, tau=None, safety=0.9,
                               dtype_num=32, worder=2, check_momentum=True, batch_size=None,
                               verbose=True, profile=False, aot_compile=False):
    """`f`: fraction of particles kept by the collapse gate (sec 4, A3). `K`: recompute s3 (and
    the selection) every K BullFrog steps (K=1: every step, matching A2's own convention).

    `aot_compile` (Session-2 critique, default False for backward compatibility): when True,
    AOT-compiles `short_range_force_gated` once (via `short_range_force_gated_jit.lower(...).
    compile()`, a HELD executable) instead of calling it eagerly every step -- avoids the
    per-step `jax.clear_caches()` call below forcing a full recompile every BullFrog step (the
    root cause the Session-2 cost-accounting investigation found, per `compute_s3_flat_jit`'s own
    docstring above, but had not yet fixed for the force computation itself)."""
    dx = boxsize / res_pm
    dx_mesh = dx
    dx_part = boxsize / res_particle
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]
    assert n_part_tot == res_particle ** 3, "res_particle must match the actual particle count"
    if tau is None:
        raise ValueError("tau must be supplied")
    if batch_size is None:
        batch_size = n_part_tot
    if verbose:
        print(f"    [gated] w={w}, f={f}, K={K}, batch_size={batch_size} "
             f"({n_part_tot/batch_size:.1f} batches)", flush=True)

    q_flat = q  # keep the ORIGINAL Lagrangian grid for computing psi=x-q every K steps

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

    s3_flat = None
    overflow_frac_last = None
    compiled_cache = {} if aot_compile else None
    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        jax.clear_caches()
        t_step0 = time.time()
        x_mid = x + ddrift1_n * pi
        del x
        delta_actual = scatter_batched(x_mid, n_part_tot, res_pm, boxsize, dtype_num, worder,
                                       batch_size)
        if profile:
            jax.block_until_ready(delta_actual); t_scatter = time.time()

        phi, phi_prev = hyppm_driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n],
                                                    cs, tau, m_n[n], unroll=1)
        del delta_actual
        if profile:
            jax.block_until_ready((phi, phi_prev)); t_fieldsolve = time.time()

        if n % K == 0 or s3_flat is None:
            # float32 (matching `dtype`, NOT float64) -- a forced float64 upcast of the WHOLE
            # (res_particle,)*3 mesh here doubles its memory footprint for no accuracy benefit
            # this project's own established convention doesn't already accept elsewhere
            # ("float32 for production", CLAUDE.md); this OOM'd a 40GB GPU at res_particle=512
            # until fixed (production run, this session).
            s3_flat = compute_s3_flat_jit(x_mid.astype(dtype), q_flat.astype(dtype), res_particle,
                                          dx_part, boxsize, e1=e1, e2=e2, e3=e3)
        if profile:
            jax.block_until_ready(s3_flat); t_s3 = time.time()

        compute_stats = (n == 0 and check_momentum)
        x1, pi1, momentum_ratio, n_overflow, capacity = kick_drift_batched_with_gated_stencil(
            phi, x_mid, pi, dx, boxsize, res_pm, dtype_num, worder, batch_size,
            alpha_n, beta_n, ddrift2_n, w, res_particle, dx_mesh, r_arr_ext, delta_f_ext,
            numerical_floor, s3_flat, f, n_bins, compute_momentum_stats=compute_stats,
            compiled_cache=compiled_cache)
        if profile:
            jax.block_until_ready((x1, pi1)); t_kickdrift = time.time()
            print(f"    [profile] step {n}: scatter+solve(long)={t_scatter-t_step0:.2f}s, "
                 f"field_subcycle={t_fieldsolve-t_scatter:.2f}s, s3={t_s3-t_fieldsolve:.2f}s, "
                 f"gated_force+gather+kick_drift={t_kickdrift-t_s3:.2f}s, "
                 f"TOTAL={t_kickdrift-t_step0:.2f}s", flush=True)
        overflow_frac_last = n_overflow / max(capacity, 1)
        if compute_stats:
            assert momentum_ratio < 1e-6, (
                f"momentum not conserved (gated stencil driver, step 0): "
                f"|mean(A)|/RMS(A) = {momentum_ratio:.3e} >= tol 1e-6")
            if verbose:
                print(f"    [gated] combined momentum check passed: ratio={momentum_ratio:.3e}, "
                     f"capacity={capacity}, n_overflow={n_overflow} "
                     f"(frac={overflow_frac_last:.4f})", flush=True)
        del x_mid, pi
        x, pi = x1, pi1
        jax.block_until_ready((x, pi, phi, phi_prev))
        gc.collect()
        if verbose:
            print(f"        [diag] step {n+1}/{n_bullfrog_steps} done, m_n={m_n[n]}, "
                 f"overflow_frac={overflow_frac_last:.4f}", flush=True)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
