"""Combines, in one driver, everything validated this session (per explicit user instruction to
promote grouped-scan + coarse-init, and to use the "best available" driver for the decisive Abacus
res_pm=768 comparison): `run_no_split_production_scan.py`'s own single-group masked-scan+
apply_correction machinery (unchanged, reused as the base), PLUS:

1. GROUPED scan (MOVING_MESH_RESULTS.md, "schedule-shape sweep" section) -- pads each BullFrog
   step's inner substep scan only to its OWN group's max(m_n), not the global max, cutting the
   `lax.scan` padding tax (1.899x -> as low as ~1.03-1.56x depending on the m_n profile's own
   shape) at ZERO accuracy cost (the underlying m_n values are unchanged; only the scan/padding
   STRUCTURE changes). Grouping computed fresh per config via `best_2group_split` (works for any
   monotonic m_n profile, which every config in this project has -- see MOVING_MESH_RESULTS.md for
   why: early BullFrog steps span more elapsed conformal time at fixed CFL-safe deta).
2. Coarse-solve-and-prolongate initial condition (`coarse_initial_solve.py`) -- removes the
   one-time full-resolution FFT for the z_init warm start, closing the res_pm=768 cuFFT-scratch-
   buffer blocker. Verified to machine precision at the fiducial config (MOVING_MESH_RESULTS.md).
3. `warm_start_predictor="growth_scaled"` (H-13) -- rescales BOTH (phi, phi_prev) by
   `D(a_n)/D(a_prev)` before each step's field solve. A free accuracy improvement even at full
   budget (validated against E4, now promoted into `hyppm.driver.run_no_split` itself); here
   included for the SAME accuracy benefit at res_pm=768's own real production config.

Verification: `verify_v2_driver.py` checks this reduces EXACTLY to `run_no_split_production_scan`
when `use_grouped_scan=False, coarse_init_factor=None, warm_start_predictor=None` (all new levers
off), and separately reproduces already-known accuracy numbers with each lever turned on
individually.
"""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, kernelsplit, hyperbolic
from hyppm.operators import apply_laplacian, gradient
from hyppm.forcesplit import growth_D

from composite_ratio_refit_general import refit_composite_ratio
from coarse_initial_solve import coarse_solve_and_prolongate
from run_no_split_scan_grouped import best_2group_split


def field_subcycle_masked(phi, phi_prev, delta_res, dx, deta, cs, tau, m, max_m, unroll=8):
    """Same as run_no_split_production_scan.py's own version, EXCEPT `max_m` must be a static
    Python int here (the scan length), not a per-step traced array element -- it is the same for
    every step WITHIN one group's own `jax.lax.scan` call (closed over by the caller), never part
    of the scanned `per_step` tuple. (The original single-group driver could get away with passing
    `max_m` as a scanned-and-ignored value since it truly was a global constant either way; the
    grouped version needs each group's own call to use ITS OWN group-local max_m as the actual scan
    length, which JAX requires to be static.)"""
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


def _groups_for(m_n, use_grouped_scan):
    """Returns a tuple of contiguous index-groups. `use_grouped_scan=False` -> one group (matches
    run_no_split_production_scan.py's own single global max_m exactly). `True` -> the padding-
    minimizing 2-way split (generalizes to any monotonic m_n profile -- every config in this
    project has one, per MOVING_MESH_RESULTS.md's own schedule-shape finding)."""
    n = len(m_n)
    if not use_grouped_scan or n < 2:
        return (tuple(range(n)),)
    best_k, _ = best_2group_split(list(m_n))
    return (tuple(range(0, best_k)), tuple(range(best_k, n)))


@functools.lru_cache(maxsize=32)
def _build_scan_loop_v2(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                        worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, gscales, c0, c1, c2,
                        chunk_size, subcycle_unroll, use_grouped_scan, coarse_init_factor,
                        warm_start_predictor, apply_correction):
    """Note: `cosmo` (a non-pytree DISCO-DJ object) is deliberately NOT a parameter here -- passing
    it into an `lru_cache`-decorated function risks relying on default identity-based hashing in a
    way this project's own established builders (`run_no_split_scan._build_jitted_scan_loop`, etc.)
    all avoid. `gscales` (already-extracted plain floats) is computed by the caller instead."""
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3
    groups = _groups_for(m_n, use_grouped_scan)

    m_n_arr = jnp.asarray(m_n, dtype=jnp.int32)
    deta_n_arr = jnp.asarray(deta_n, dtype=dtype)
    alphas_arr = jnp.asarray(alphas, dtype=dtype)
    betas_arr = jnp.asarray(betas, dtype=dtype)
    ddrift1s_arr = jnp.asarray(ddrift1s, dtype=dtype)
    ddrift2s_arr = jnp.asarray(ddrift2s, dtype=dtype)
    if warm_start_predictor == "growth_scaled":
        gscale_arr = jnp.asarray(gscales, dtype=dtype)
    elif warm_start_predictor is not None:
        raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

    def corrected_acceleration(phi, delta_res, x_mid):
        if apply_correction:
            # only computed (and only materializes the extra mesh-shaped apply_laplacian
            # temporary) when actually needed -- at res_pm=768 this alone is the difference
            # between fitting and a genuine RESOURCE_EXHAUSTED, since XLA does not reliably
            # dead-code-eliminate a c1=c2=0.0 blend on its own (confirmed directly: the original
            # single-branch version, always computing Ls regardless of c0/c1/c2, OOM'd even with
            # apply_correction=False passed in).
            Ls = apply_laplacian(delta_res, dx)
            phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        else:
            phi_corrected = phi
        acc_grid = [-gradient(phi_corrected, dx, axis=ax) for ax in range(3)]
        return jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                                 dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
                          for ax in range(3)], axis=-1)

    def make_step_body(max_m_g):
        """`max_m_g` is closed over (a static Python int, this group's own max(m_n)) -- NOT part
        of the scanned per_step tuple, since jax.lax.scan's own inner scan length must be static."""
        def step_body(carry, per_step):
            x, pi, phi, phi_prev = carry
            alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val = per_step[:6]
            if warm_start_predictor == "growth_scaled":
                gscale = per_step[6]
                phi = phi * gscale
                phi_prev = phi_prev * gscale

            x_mid = x + ddrift1_n * pi
            mesh0 = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                                   worder=worder, chunk_size=chunk_size)
            phi, phi_prev = field_subcycle_masked(phi, phi_prev, delta_actual, dx, deta_n_val, cs, tau,
                                                  m_n_val, max_m_g, unroll=subcycle_unroll)
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return (x1, pi1, phi, phi_prev), A_mid
        return step_body

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                         chunk_size=chunk_size)
        if coarse_init_factor is not None:
            phi = coarse_solve_and_prolongate(delta0, boxsize, factor=coarse_init_factor).astype(dtype)
        else:
            phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi

        carry = (x, pi, phi, phi_prev)
        A_mid_first = None
        for group in groups:
            idx = onp.asarray(group)
            max_m_g = int(max(m_n[i] for i in group))
            per_step_fields = [alphas_arr[idx], betas_arr[idx], ddrift1s_arr[idx], ddrift2s_arr[idx],
                              deta_n_arr[idx], m_n_arr[idx]]
            if warm_start_predictor == "growth_scaled":
                per_step_fields.append(gscale_arr[idx])
            per_step_group = tuple(per_step_fields)
            carry, A_mid_group = jax.lax.scan(make_step_body(max_m_g), carry, per_step_group)
            if A_mid_first is None:
                A_mid_first = A_mid_group[0]

        x, pi, phi, phi_prev = carry
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_no_split_production_scan_v2(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini,
                                    a_end, n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None,
                                    safety=0.9, dtype_num=64, worder=2, check_momentum=True,
                                    apply_correction=True, chunk_size=None, subcycle_unroll=8,
                                    use_grouped_scan=True, coarse_init_factor=2,
                                    warm_start_predictor=None):
    """Drop-in replacement for `run_no_split_production_scan.run_no_split_production_scan`, same
    signature plus four new opt-in kwargs (`use_grouped_scan`, `coarse_init_factor`,
    `warm_start_predictor`, all documented in the module docstring). Defaults for the three new
    accuracy/cost levers are the RECOMMENDED settings for new work (matching this project's own
    established convention for `apply_correction`/`warm_start_predictor` elsewhere) -- pass
    `use_grouped_scan=False, coarse_init_factor=None, warm_start_predictor=None` to reproduce
    `run_no_split_production_scan`'s own exact behavior."""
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
    all_a = tuple(float(a) for a in schedule["all_a"])

    if warm_start_predictor == "growth_scaled":
        # computed here (plain eager Python, cosmo used directly) -- never passed into the
        # lru_cache-decorated builder itself, matching this project's established convention.
        gscales = tuple(float(growth_D(cosmo, all_a[n + 1]) / growth_D(cosmo, all_a[n]))
                       for n in range(n_bullfrog_steps))
    else:
        gscales = None

    if apply_correction:
        c = refit_composite_ratio(res_pm, boxsize)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    scan_loop = _build_scan_loop_v2(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                    dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s,
                                    gscales, c0, c1, c2, chunk_size, subcycle_unroll, use_grouped_scan,
                                    coarse_init_factor, warm_start_predictor, apply_correction)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = scan_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_production_scan_v2, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
