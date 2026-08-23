"""`jax.lax.scan`-over-BullFrog-steps rewrite of `run_no_split_production._build_jitted_loop`, per
direct critique: the outer loop there is a plain Python `for n in range(n_bullfrog_steps)`, UNROLLED
at trace time -- XLA must materialize up to `n_bullfrog_steps` (6) literal copies of every mesh-
shaped intermediate (`phi`, `phi_prev`, `delta_actual`, the composite-correction's `apply_laplacian`
term, per-axis gradients) simultaneously, which is exactly what made res_pm=768 OOM (needing ~90GB,
confirmed and diagnosed in RESULTS.md). A `jax.lax.scan` holds only ONE copy of these buffers live
across iterations.

The real obstacle, not glossed over: `driver.field_subcycle`'s own inner substep scan uses
`length=m` where `m` (`m_n[n]`, the CFL-derived substep count) is a STATIC Python int, chosen
freshly per BullFrog step outside any tracing context -- it VARIES across the 6 steps (each step's
own elapsed conformal time differs). Wrapping the OUTER loop in `jax.lax.scan` makes `m_n[n]` a
TRACED array element, which `jax.lax.scan`'s own `length` argument cannot accept (must be static).
Standard fix, applied here WITHOUT touching the validated `hyppm.driver.field_subcycle` itself (a
production function used by every other driver in this codebase -- this file is a scoped,
investigations-level duplicate specifically for this need): pad every step's inner substep scan to
a SINGLE static `max_m = max(m_n)` (computed once, outside any tracing, from the already-known
`m_n` tuple), and mask each substep with `jax.lax.scan`'s own PER-ITERATION index `i` against that
step's own (traced) `m_n_val` via `jnp.where` -- iterations past `m_n_val` are pure no-ops on the
(phi, phi_prev) carry (mathematically inert, not an approximation), contributing nothing beyond
some wasted (but bounded, since `max_m` is only the max across 6 steps, not orders of magnitude
larger than any individual step's own `m_n[n]`) FLOPs.

Verification ladder (see `verify_scan_loop.py`): bit-identical regression against the EXISTING
unrolled `_build_jitted_loop` at a small scale where both fit, BEFORE trusting this at res_pm=768.
"""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, kernelsplit, hyperbolic
from hyppm.operators import apply_laplacian, gradient

from composite_ratio_refit_general import refit_composite_ratio


def field_subcycle_masked(phi, phi_prev, delta_res, dx, deta, cs, tau, m, max_m, unroll=8):
    """Exact reimplementation of `driver.field_subcycle`'s own math (hoisted zero-mode projection,
    `hyperbolic.step_no_projection`), generalized to accept a TRACED `m` by padding the scan to a
    static `max_m` and masking iterations `i>=m` as no-ops on the carry. Reduces EXACTLY to
    `driver.field_subcycle` when `m==max_m` (no masking ever triggers) -- verified directly in
    `verify_scan_loop.py`, not just argued."""
    delta_res_projected = delta_res - jnp.mean(delta_res)
    step_fn = hyperbolic.step_no_projection

    def body(carry, i):
        a, b = carry
        a_new, b_new = step_fn(a, b, delta_res_projected, dx, deta, cs, tau)
        valid = i < m
        a_out = jnp.where(valid, a_new, a)
        b_out = jnp.where(valid, b_new, b)
        return (a_out, b_out), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), jnp.arange(max_m), unroll=unroll)
    return phi, phi_prev


@functools.lru_cache(maxsize=32)
def _build_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                     worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2,
                     chunk_size, subcycle_unroll=8):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3
    max_m = int(max(m_n))

    m_n_arr = jnp.asarray(m_n, dtype=jnp.int32)
    deta_n_arr = jnp.asarray(deta_n, dtype=dtype)
    alphas_arr = jnp.asarray(alphas, dtype=dtype)
    betas_arr = jnp.asarray(betas, dtype=dtype)
    ddrift1s_arr = jnp.asarray(ddrift1s, dtype=dtype)
    ddrift2s_arr = jnp.asarray(ddrift2s, dtype=dtype)

    def corrected_acceleration(phi, delta_res, x_mid):
        Ls = apply_laplacian(delta_res, dx)
        phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        acc_grid = [-gradient(phi_corrected, dx, axis=ax) for ax in range(3)]
        return jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                                 dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
                          for ax in range(3)], axis=-1)

    def step_body(carry, per_step):
        x, pi, phi, phi_prev = carry
        alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val = per_step
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                               worder=worder, chunk_size=chunk_size)
        phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, dx, deta_n_val, cs, tau,
                                              m_n_val, max_m, unroll=subcycle_unroll)
        A_mid = corrected_acceleration(phi, delta_actual, x_mid)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        return (x1, pi1, phi, phi_prev), A_mid

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                         chunk_size=chunk_size)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi

        per_step = (alphas_arr, betas_arr, ddrift1s_arr, ddrift2s_arr, deta_n_arr, m_n_arr)
        (x, pi, phi, phi_prev), A_mid_all = jax.lax.scan(
            step_body, (x, pi, phi, phi_prev), per_step, length=n_bullfrog_steps)
        return x, pi, A_mid_all[0]

    return jax.jit(full_loop)


def run_no_split_production_scan(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                                 n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                                 dtype_num=64, worder=2, check_momentum=True, apply_correction=True,
                                 chunk_size=None, subcycle_unroll=8):
    """Same signature/behavior as `run_no_split_production.run_no_split_production`, scan-based
    outer loop. See module docstring for the masking mechanism and why it's needed."""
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
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = tuple(float(d) for d in deta_n)
    m_n = tuple(int(m) for m in m_n)
    alphas = tuple(float(a) for a in schedule["alpha"])
    betas = tuple(float(b) for b in schedule["beta"])
    ddrift1s = tuple(float(d) for d in schedule["ddrift1"])
    ddrift2s = tuple(float(d) for d in schedule["ddrift2"])

    if apply_correction:
        c = refit_composite_ratio(res_pm, boxsize)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    scan_loop = _build_scan_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                 dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s,
                                 c0, c1, c2, chunk_size, subcycle_unroll=subcycle_unroll)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = scan_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_production_scan, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
