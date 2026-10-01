"""Domain-expert critique, item 4 (the one flagged as actually reaching the ~1-minute target):
a two-grid COARSE PREDICTOR, mechanistically DISTINCT from the two multigrid variants this
project already tried and rejected (`multigrid_hyperbolic.py`'s correction-scheme V-cycle and
Full Approximation Scheme):

- Correction-scheme V-cycle: coarse level solves a ONE-SHOT, COLD-STARTED residual correction
  every macro-step, ADDED to the fine level's own (already-running) state. Decisive negative at
  every tau/half-width/smoother configuration tested (CLAUDE.md, extensive account).
- FAS: coarse level carries PERSISTENT state and evolves via ITS OWN leapfrog dynamics (an
  independent "shadow simulation"), nudging the fine level via a prolonged CHANGE. A real, but
  small (~5-10%) and BUDGET-SHRINKING win -- the improvement gets smaller, not bigger, as the
  fine-pass budget shrinks, the opposite of what a "coarse solve buys cheaper fine passes"
  strategy needs.

**This module's own idea (nested iteration / full-multigrid-style warm start): solve the coarse
mesh's OWN elliptic problem (of the CURRENT restricted source) to near-convergence via LOCAL
relaxation every step, then use the PROLONGED coarse solution to REPLACE the fine level's warm
start entirely (not add a correction on top of whatever the fine level already had) -- only then
run a small number of fine passes to clean up the short-wavelength residual the coarse mesh
cannot resolve.** This is the standard "nested iteration"/full-multigrid idea (a coarse SOLVE, not
a coarse CORRECTION), never tried in this project before -- and unlike FAS's additive nudge, it
does not depend on the fine level's own smoother having already reduced the low-frequency content
before the correction is even relevant.

**Honesty check, stated up front and not glossed over**: this prototype is NOT bit-reversible
(prolongation itself is not invertible, and phi/phi_prev are being fully REPLACED, not carried
alongside an explicit auxiliary correction the way `mg_vcycle_step`'s own `e_fine` scheme allows
exact inversion). This project's own "field solver must stay bit-reversible" non-negotiable is
NOT satisfied here -- this is explicitly a viability probe (does the ACCURACY/cost tradeoff exist
at all before investing in a reversible formulation), mirroring how earlier investigations in this
project (e.g. tessellation) also deferred a non-negotiable until basic viability was established.

Same small (RES_PM=96, BOXSIZE=500, N_P=6) toy config as every other multigrid test in this
project, for direct, apples-to-apples comparability against the ALREADY-ESTABLISHED baselines:
plain no-correction (50 fine passes/step) = (1-r=0.0463, P_ratio dev=0.391); best FAS =
(1-r~0.037-0.045, P_ratio dev~0.354-0.370).
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import hyperbolic, driver, kernelsplit
from hyppm.attic.telescoped_long_channel import local_restrict, prolongate
from discodj.core.scatter_and_gather import scatter


def nested_iteration_step(phi, phi_prev, phi_coarse, phi_coarse_prev, delta_res_fine, dx_fine,
                          deta_fine, dx_coarse, deta_coarse, cs, tau_fine, tau_coarse, factor,
                          half_width, k_coarse, k_fine):
    """One per-BullFrog-step field solve via nested iteration. `phi_coarse`/`phi_coarse_prev` are
    the coarse level's own PERSISTENT (recycled across steps) state -- warm-starting the coarse
    solve itself, exactly like the fine level's own established "recycling" convention, cheap
    insurance against needing to converge the coarse level from scratch every step.

    Returns (phi_next, phi_prev_next, phi_coarse_next, phi_coarse_prev_next). NOT reversible (see
    module docstring)."""
    delta_coarse = local_restrict(delta_res_fine, factor, half_width)
    phi_coarse_next, phi_coarse_prev_next = driver.field_subcycle(
        phi_coarse, phi_coarse_prev, delta_coarse, dx_coarse, deta_coarse, cs, tau_coarse, k_coarse)

    phi_fine_warm = prolongate(phi_coarse_next, factor, half_width, phi.shape)
    # The fine level's own warm start is REPLACED (both phi and phi_prev set to the SAME
    # prolonged value -- an "at rest" restart, matching how this project's own a_ini bootstrap
    # uses phi=phi_prev), not corrected additively -- the defining difference from FAS. Found (by
    # direct test) to be a decisive, understandable FAILURE: this discards the fine level's own
    # accumulated VELOCITY (phi-phi_prev) and all HIGH-k content every step, not just its
    # low-k error -- see `additive=True` below for the fix, which behaves like FAS instead.
    phi_next, phi_prev_next = driver.field_subcycle(
        phi_fine_warm, phi_fine_warm, delta_res_fine, dx_fine, deta_fine, cs, tau_fine, k_fine)
    return phi_next, phi_prev_next, phi_coarse_next, phi_coarse_prev_next


def nested_iteration_step_additive(phi, phi_prev, phi_coarse, phi_coarse_prev, delta_res_fine,
                                   dx_fine, deta_fine, dx_coarse, deta_coarse, cs, tau_fine,
                                   tau_coarse, factor, half_width, k_coarse, k_fine):
    """Hybrid: solve the coarse level TOWARD CONVERGENCE each step (this module's own idea,
    `k_coarse` passes, NOT a leapfrog "shadow" that itself needs time to relax like FAS's coarse
    level), but apply it as an ADDITIVE correction relative to the fine level's own restricted
    current value -- `mg_fas_step`'s exact formula -- instead of a full replacement, so the fine
    level's own velocity (phi-phi_prev) and high-k content are PRESERVED, not discarded."""
    delta_coarse = local_restrict(delta_res_fine, factor, half_width)
    phi_coarse_next, phi_coarse_prev_next = driver.field_subcycle(
        phi_coarse, phi_coarse_prev, delta_coarse, dx_coarse, deta_coarse, cs, tau_coarse, k_coarse)

    phi_fine_restricted = local_restrict(phi, factor, half_width)
    e_fine = prolongate(phi_coarse_next - phi_fine_restricted, factor, half_width, phi.shape)
    phi_c = phi + e_fine
    phi_prev_c = phi_prev + e_fine

    phi_next, phi_prev_next = driver.field_subcycle(
        phi_c, phi_prev_c, delta_res_fine, dx_fine, deta_fine, cs, tau_fine, k_fine)
    return phi_next, phi_prev_next, phi_coarse_next, phi_coarse_prev_next


def run_nested_iteration(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                         n_bullfrog_steps, cs, tau_fine, tau_coarse, factor, half_width, k_fine,
                         k_coarse, safety=0.9, dtype_num=64, worder=2, check_momentum=True,
                         additive=False):
    step_fn = nested_iteration_step_additive if additive else nested_iteration_step
    dx_fine = boxsize / res_pm
    dx_coarse = dx_fine * factor
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    deta_fine = float(hyperbolic.max_stable_deta(dx_fine, cs, safety=safety))
    deta_coarse = float(hyperbolic.max_stable_deta(dx_coarse, cs, safety=safety))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)

    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    delta0_coarse = local_restrict(delta0, factor, half_width)
    phi_coarse = driver.fft_poisson_solve(delta0_coarse, boxsize).astype(dtype)
    phi_coarse_prev = phi_coarse

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                               worder=worder)

        phi, phi_prev, phi_coarse, phi_coarse_prev = step_fn(
            phi, phi_prev, phi_coarse, phi_coarse_prev, delta_actual, dx_fine, deta_fine,
            dx_coarse, deta_coarse, cs, tau_fine, tau_coarse, factor, half_width, k_coarse, k_fine)

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx_fine, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)
        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_nested_iteration, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}
