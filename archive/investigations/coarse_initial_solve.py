"""MOVING_MESH_IMPLEMENTATION.md Item 0, follow-up per user critique (item 4): the res_pm=768
memory wall remaining AFTER the lax.scan fix is a single, ONE-TIME cuFFT scratch buffer
(`3.38GiB`) for `driver.fft_poisson_solve`'s own initial warm-start solve at `z_init` -- not a
per-step cost. That field is nearly linear and very smooth (2LPT-level), so it does not need a
full-resolution exact FFT solve: block-average the density down to a COARSE mesh (`res_pm/factor`,
an `8x`-smaller FFT at `factor=2`), FFT-Poisson-solve there, and upsample the result back to the
fine mesh via trilinear interpolation. The subsequent field-subcycle relaxation (already
established, this project's own repeated warm-start-predictor finding) corrects any residual from
the approximate initial guess -- this is not a new mechanism, just the same "recycling/growth-
scaled predictor" logic applied to the VERY FIRST step's own initial condition instead of a
carried-over previous-step potential.

This REMOVES the one remaining full-resolution FFT from `run_no_split`'s entire per-run cost,
closing the "no FFT in the hot path" exception this project's own non-negotiables section already
flags as a deliberate, scoped, one-off relaxation -- after this fix, there is no FFT anywhere at
all at the FINE mesh resolution, only a small one at the coarse mesh.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm import driver


def block_average(field, factor):
    """(res,res,res) -> (res/factor,res/factor,res/factor), mean over each factor^3 block --
    conserves total mass exactly (a plain reshape-and-mean, no interpolation)."""
    res = field.shape[0]
    assert res % factor == 0
    res_c = res // factor
    return field.reshape(res_c, factor, res_c, factor, res_c, factor).mean(axis=(1, 3, 5))


def coarse_solve_and_prolongate(delta_fine, boxsize, factor=2):
    """Returns phi_fine_approx: solve Poisson on a `factor`-coarsened mesh, then trilinearly
    upsample back to the fine mesh's own shape."""
    res_fine = delta_fine.shape[0]
    delta_coarse = block_average(delta_fine, factor)
    phi_coarse = driver.fft_poisson_solve(delta_coarse, boxsize)
    phi_fine_approx = jax.image.resize(phi_coarse, (res_fine,) * 3, method="linear")
    return phi_fine_approx


def run_no_split_coarse_init(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                             n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                             dtype_num=64, worder=2, check_momentum=True, coarse_factor=2,
                             warm_start_predictor=None):
    """Exact copy of `driver.run_no_split`'s own loop, with ONLY the initial `phi` construction
    replaced (coarse solve + prolongate instead of a full-resolution FFT) -- everything else,
    including the per-step field_subcycle relaxation and force computation, is untouched hyppm
    code, imported and reused directly."""
    from hyppm import hyperbolic, kernelsplit
    from hyppm.operators import apply_laplacian
    from hyppm.forcesplit import growth_D
    from discodj.core.scatter_and_gather import scatter

    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)

    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    phi = coarse_solve_and_prolongate(delta0, boxsize, factor=coarse_factor).astype(dtype)
    phi_prev = phi

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        if warm_start_predictor == "growth_scaled":
            a_n = float(schedule["all_a"][n + 1])
            a_prev = float(schedule["all_a"][n])
            gscale = growth_D(cosmo, a_n) / growth_D(cosmo, a_prev)
            phi = phi * gscale
            phi_prev = phi_prev * gscale

        x_mid = x + ddrift1_n * pi
        mesh0_ = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0_, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)
        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split_coarse_init, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
