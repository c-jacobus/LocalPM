"""Bisection test for the v2 memory regression, per user critique: "bisect by removing code, not
by setting parameters to zero." The ONE structural difference between `run_no_split_production_
scan_v2.py` (OOMs at res_pm=768/512-matched even with every extra lever disabled) and
`run_no_split_scan_coarseinit.py` (proven to work at those exact scales) is the MASKING MECHANISM:
v2 inherited a per-iteration TRACED-m + `jnp.arange(max_m)` + index-compare masking function from
`run_no_split_production_scan.py`, while the proven-working driver uses a precomputed 2D BOOLEAN
ARRAY masking function from `run_no_split_scan.py`/`run_no_split_scan_grouped.py`. This file is an
EXACT copy of v2, with ONLY that one function (and the per-step tuple construction it needs)
swapped to the other convention -- everything else (corrected_acceleration, coarse-init,
growth-scaled predictor, grouping) is unchanged code, not a flag toggle.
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


def field_subcycle_masked_2d(phi, phi_prev, delta_res, dx, deta, cs, tau, active_mask, unroll=8):
    """The OTHER masking convention (precomputed 2D boolean array `active_mask`, shape (max_m,),
    scanned directly as the xs -- no jnp.arange, no traced-m index compare), verbatim from
    `run_no_split_scan.field_subcycle_masked` / `run_no_split_scan_grouped.py`."""
    delta_res_projected = delta_res - jnp.mean(delta_res)
    step_fn = hyperbolic.step_no_projection

    def body(carry, active):
        a, b = carry
        a_next, b_next = step_fn(a, b, delta_res_projected, dx, deta, cs, tau)
        a_out = jnp.where(active, a_next, a)
        b_out = jnp.where(active, b_next, b)
        return (a_out, b_out), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), active_mask, unroll=unroll)
    return phi, phi_prev


def _groups_for(m_n, use_grouped_scan):
    n = len(m_n)
    if not use_grouped_scan or n < 2:
        return (tuple(range(n)),)
    best_k, _ = best_2group_split(list(m_n))
    return (tuple(range(0, best_k)), tuple(range(best_k, n)))


@functools.lru_cache(maxsize=32)
def _build_scan_loop_v3(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                        worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, gscales, c0, c1, c2,
                        chunk_size, subcycle_unroll, use_grouped_scan, coarse_init_factor,
                        warm_start_predictor, apply_correction):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3
    groups = _groups_for(m_n, use_grouped_scan)

    alphas_arr = jnp.asarray(alphas, dtype=dtype)
    betas_arr = jnp.asarray(betas, dtype=dtype)
    ddrift1s_arr = jnp.asarray(ddrift1s, dtype=dtype)
    ddrift2s_arr = jnp.asarray(ddrift2s, dtype=dtype)
    deta_n_arr = jnp.asarray(deta_n, dtype=dtype)
    if warm_start_predictor == "growth_scaled":
        gscale_arr = jnp.asarray(gscales, dtype=dtype)
    elif warm_start_predictor is not None:
        raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

    def corrected_acceleration(phi, delta_res, x_mid):
        if apply_correction:
            Ls = apply_laplacian(delta_res, dx)
            phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        else:
            phi_corrected = phi
        acc_grid = [-gradient(phi_corrected, dx, axis=ax) for ax in range(3)]
        return jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                                 dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
                          for ax in range(3)], axis=-1)

    def make_step_body(active_mask_g):
        """`active_mask_g`: (len(group), max_m_g) boolean, PRECOMPUTED and closed over -- the
        per-step scanned tuple carries a per-step SLICE of it (active_mask_g[gi]), not a scalar m.

        Scan output is `None` (bisection fix vs the original v2/v3: the original returned `A_mid`
        as a scan `ys`, which `jax.lax.scan` stacks into a (n_steps, n_part_tot, 3) array held live
        for the WHOLE scan -- unlike `run_no_split_scan_coarseinit.py`'s own proven-working
        `outer_body`, which discards its per-step output entirely. Momentum conservation is instead
        checked via a separate, single, cheap recomputation of just the first substep -- see
        `run_no_split_production_scan_v3` below."""
        def step_body(carry, per_step):
            x, pi, phi, phi_prev = carry
            alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, active_mask_n = per_step[:6]
            if warm_start_predictor == "growth_scaled":
                gscale = per_step[6]
                phi = phi * gscale
                phi_prev = phi_prev * gscale

            x_mid = x + ddrift1_n * pi
            mesh0 = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                                   worder=worder, chunk_size=chunk_size)
            phi, phi_prev = field_subcycle_masked_2d(phi, phi_prev, delta_actual, dx, deta_n_val,
                                                     cs, tau, active_mask_n, unroll=subcycle_unroll)
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return (x1, pi1, phi, phi_prev), None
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
        for group in groups:
            idx = onp.asarray(group)
            max_m_g = int(max(m_n[i] for i in group))
            active_mask_g = onp.zeros((len(group), max_m_g), dtype=bool)
            for gi, i in enumerate(group):
                active_mask_g[gi, :m_n[i]] = True
            active_mask_g = jnp.asarray(active_mask_g)

            per_step_fields = [alphas_arr[idx], betas_arr[idx], ddrift1s_arr[idx], ddrift2s_arr[idx],
                              deta_n_arr[idx], active_mask_g]
            if warm_start_predictor == "growth_scaled":
                per_step_fields.append(gscale_arr[idx])
            per_step_group = tuple(per_step_fields)
            carry, _ = jax.lax.scan(make_step_body(active_mask_g), carry, per_step_group)

        x, pi, phi, phi_prev = carry
        return x, pi

    def first_step_acceleration(x, pi):
        """A single, cheap, standalone recomputation of step 0's own A_mid -- for the momentum-
        conservation check only. Kept OUT of the main scan (see make_step_body's docstring) so the
        scan never accumulates a per-step ys."""
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                         chunk_size=chunk_size)
        if coarse_init_factor is not None:
            phi = coarse_solve_and_prolongate(delta0, boxsize, factor=coarse_init_factor).astype(dtype)
        else:
            phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        if warm_start_predictor == "growth_scaled":
            phi = phi * gscale_arr[0]
        x_mid = x + ddrift1s_arr[0] * pi
        mesh0_ = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                              worder=worder, chunk_size=chunk_size)
        max_m0 = int(m_n[0])
        active_mask_0 = jnp.ones((max_m0,), dtype=bool)
        phi_next, _ = field_subcycle_masked_2d(phi, phi, delta_actual, dx, deta_n_arr[0], cs, tau,
                                              active_mask_0, unroll=subcycle_unroll)
        return corrected_acceleration(phi_next, delta_actual, x_mid)

    return jax.jit(full_loop), jax.jit(first_step_acceleration)


def run_no_split_production_scan_v3(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini,
                                    a_end, n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None,
                                    safety=0.9, dtype_num=64, worder=2, check_momentum=True,
                                    apply_correction=True, chunk_size=None, subcycle_unroll=8,
                                    use_grouped_scan=True, coarse_init_factor=2,
                                    warm_start_predictor=None):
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
        gscales = tuple(float(growth_D(cosmo, all_a[n + 1]) / growth_D(cosmo, all_a[n]))
                       for n in range(n_bullfrog_steps))
    else:
        gscales = None

    if apply_correction:
        c = refit_composite_ratio(res_pm, boxsize)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    scan_loop, first_step_fn = _build_scan_loop_v3(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx,
                                                   cs, tau, dtype_num, worder, m_n, deta_n, alphas,
                                                   betas, ddrift1s, ddrift2s, gscales, c0, c1, c2,
                                                   chunk_size, subcycle_unroll, use_grouped_scan,
                                                   coarse_init_factor, warm_start_predictor,
                                                   apply_correction)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    if check_momentum:
        A_mid_first = first_step_fn(x0, pi0)
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_production_scan_v3, step 0")

    x, pi = scan_loop(x0, pi0)

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
