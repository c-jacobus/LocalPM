"""Multigrid-style multi-level hyperbolic relaxation (#3 from the architecture discussion),
built and tested per the user's own explicit instruction after 3 rounds of mixed-resolution-mesh
fixes left a real, smaller, but not-yet-closed residual (see RESULTS.md "thirty-first session").

WHY THIS IDEA: `run_no_split` (hyppm/driver.py) relaxes the field to its elliptic (Poisson)
solution via hundreds-to-thousands of CFL-limited LOCAL explicit substeps per BullFrog step --
each substep can only propagate information `cs*deta ~ dx` per step, so long-wavelength content
takes O(N) substeps to relax at a SINGLE resolution. Multigrid's classic answer: relax the same
equation on a COARSER mesh too, where the SAME number of substeps covers `factor` times more
physical distance per substep (CFL scales with dx) -- long-wavelength error should converge with
far fewer TOTAL local passes, while everything stays a LOCAL stencil operation (no FFT anywhere),
unlike `kernelsplit`'s long-range channel. This module tests whether that theoretical benefit is
real, not just plausible.

BIT-REVERSIBILITY -- the flagged risk (CLAUDE.md: "classical multigrid restriction/prolongation is
not generally invertible ... needs real new design work to reconcile"), RESOLVED HERE, not glossed
over. The naive V-cycle (restrict the residual computed from the CURRENT phi, relax a correction on
a coarse mesh, prolongate, ADD to phi, then smooth) is NOT invertible by simple recomputation: if
the correction is computed from a state that gets modified BY that same correction, recovering the
pre-correction state during inversion requires either an implicit solve (defeats the entire
point -- this architecture exists to avoid anything but cheap local recomputation) or extra stored
state. This module takes the second, honest option: `mg_vcycle_step` returns a 3-tuple
`(phi_next, phi_secondlast, e_fine)` instead of hyperbolic.step's usual 2-tuple -- `e_fine` (the
prolongated coarse correction actually applied) is carried alongside the field state so
`mg_vcycle_step_inverse` can undo the additive correction by direct subtraction (exact, no
recomputation, no implicit solve) after unwinding the fine-level smoothing via
`driver.field_subcycle(..., inverse=True)` (unmodified, already Gate-D-validated). This is a
genuine interface change (3-tuple carry, multigrid-specific) -- `hyperbolic.step`/`step_inverse`
themselves are NOT touched, and every existing single-level gate is unaffected.

Restriction/prolongation reuse the ALREADY-VALIDATED, adjoint-consistent Hann-windowed-sinc pair
from `hyppm/attic/telescoped_long_channel.py` (`local_restrict`/`prolongate` -- momentum-exact,
matches an exact FFT-restriction ceiling in field-level accuracy, per the thirteenth session) --
not reinvented here. Per the twenty-ninth/thirtieth sessions' own finding, the dense-matmul FIR
(`_apply_fir_1d`) is the FASTER choice at production mesh sizes anyway (GPU GEMM beats
`jax.lax.conv_general_dilated` at n=512); no need to revisit that.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import hyperbolic, driver, kernelsplit
from hyppm.operators import apply_laplacian
from hyppm.attic.telescoped_long_channel import local_restrict, prolongate
from discodj.core.scatter_and_gather import scatter
from multigrid_jacobi import jacobi_relax


def mg_vcycle_step(phi, phi_prev, delta_res_fine, dx_fine, deta_fine, dx_coarse, deta_coarse,
                   cs, tau_fine, tau_coarse, factor, half_width, k_coarse, k_fine):
    """One 2-level V-cycle macro-step on a PERIODIC mesh. Returns (phi_next, phi_secondlast,
    e_fine) -- see module docstring for why the 3rd element is needed for exact inversion.

    :param phi, phi_prev: fine-mesh state (phi^n, phi^{n-1})
    :param delta_res_fine: fine-mesh source, frozen for this whole macro-step (matches
        `field_subcycle`'s own frozen-source convention)
    :param tau_fine, tau_coarse: damping used by EACH level's own relaxation -- deliberately
        SEPARATE, not one shared value (see module docstring's "smoothing wavelength" section):
        classical multigrid needs the smoother to preferentially damp HIGH-frequency (near-that-
        level's-own-Nyquist) error, not whatever scale a force-split's own k_split concept would
        have picked -- there is no k_split here (`run_no_split`'s own premise), so each level's
        damping is chosen from that level's own resolution, not inherited from either.
    :param k_coarse: number of hyperbolic.step substeps on the coarse (residual-correction) mesh,
        relaxing from a cold (0,0) start every macro-step (the correction is always a fresh,
        bounded-magnitude relaxation of the CURRENT residual, not a warm-started field in its own
        right -- keeps this exactly analogous to a classical multigrid V-cycle's correction phase)
    :param k_fine: number of hyperbolic.step substeps on the fine mesh AFTER the correction is
        applied (post-smoothing only -- see module docstring for why pre-smoothing would break
        invertibility: the residual must be computed from the UNMODIFIED carry-in `phi`, which
        stays available both forward and backward, not from an already-smoothed intermediate value)
    """
    r_fine = cs ** 2 * apply_laplacian(phi, dx_fine) - delta_res_fine
    r_coarse = local_restrict(r_fine, factor, half_width)

    shape_coarse = r_coarse.shape
    e_c0 = jnp.zeros(shape_coarse, dtype=phi.dtype)
    e_c, e_c_prev = driver.field_subcycle(e_c0, e_c0, r_coarse, dx_coarse, deta_coarse, cs, tau_coarse, k_coarse)

    e_fine = prolongate(e_c, factor, half_width, phi.shape)
    phi_c = phi + e_fine
    phi_prev_c = phi_prev + e_fine

    phi_next, phi_secondlast = driver.field_subcycle(phi_c, phi_prev_c, delta_res_fine, dx_fine,
                                                      deta_fine, cs, tau_fine, k_fine)
    return phi_next, phi_secondlast, e_fine


def mg_vcycle_step_inverse(phi_next, phi_secondlast, e_fine, delta_res_fine, dx_fine, deta_fine,
                           cs, tau_fine, k_fine):
    """Exact algebraic inverse of `mg_vcycle_step`, given the SAME `e_fine` it returned (supplied,
    never recomputed -- see module docstring for why recomputation would require an implicit
    solve). Returns (phi, phi_prev), the ORIGINAL carry-in state."""
    phi_c, phi_prev_c = driver.field_subcycle(phi_next, phi_secondlast, delta_res_fine, dx_fine,
                                              deta_fine, cs, tau_fine, k_fine, inverse=True)
    phi = phi_c - e_fine
    phi_prev = phi_prev_c - e_fine
    return phi, phi_prev


def mg_vcycle_step_jacobi(phi, phi_prev, delta_res_fine, dx_fine, deta_fine, dx_coarse,
                          cs, tau_fine, factor, half_width, omega, k_coarse, k_fine):
    """Same V-cycle structure as `mg_vcycle_step`, but the coarse-level CORRECTION solve
    (`L*e_c = r_coarse`, a genuine static elliptic problem) uses WEIGHTED JACOBI relaxation
    (`jacobi_relax`) instead of `hyperbolic.step`-based time-stepping -- the textbook multigrid
    smoother, per the user's own explicit next-step request after the exhaustive tau/half_width
    exploration found no tuning of the damped-leapfrog smoother beats plain no-correction
    relaxation. The FINE level is UNCHANGED (still `hyperbolic.step`, already confirmed near-
    optimal at this project's existing tau convention) -- Jacobi replaces ONLY the one-shot,
    discarded-after-use coarse correction, so reversibility is unaffected: `e_fine` is still
    carried as an explicit auxiliary state element and never recomputed by inverting Jacobi's own
    iteration (see module docstring's bit-reversibility section -- the same argument applies
    regardless of how `e_fine` was computed forward)."""
    r_fine = cs ** 2 * apply_laplacian(phi, dx_fine) - delta_res_fine
    r_coarse = local_restrict(r_fine, factor, half_width)

    e_c0 = jnp.zeros_like(r_coarse)
    e_c = jacobi_relax(e_c0, r_coarse, dx_coarse, omega, k_coarse)

    e_fine = prolongate(e_c, factor, half_width, phi.shape)
    phi_c = phi + e_fine
    phi_prev_c = phi_prev + e_fine

    phi_next, phi_secondlast = driver.field_subcycle(phi_c, phi_prev_c, delta_res_fine, dx_fine,
                                                      deta_fine, cs, tau_fine, k_fine)
    return phi_next, phi_secondlast, e_fine


def mg_fas_step(phi, phi_prev, phi_coarse, phi_coarse_prev, delta_res_fine, dx_fine, deta_fine,
                dx_coarse, deta_coarse, cs, tau_fine, tau_coarse, factor, half_width, k_coarse,
                k_fine):
    """Full Approximation Scheme V-cycle -- structurally different from `mg_vcycle_step`'s
    correction scheme (CS), not just a retuning of it. Per the exhaustive tau/half_width/Jacobi
    exploration above: EVERY tested configuration of the one-shot, cold-started residual
    correction was worse than or at best equal to no correction, including Jacobi's own EXACT
    fixed point -- pointing at the correction-SCHEME formulation itself, not the smoother, as the
    likely problem. FAS's own defining difference: the coarse level carries a PERSISTENT, WARM-
    STARTED state (`phi_coarse`, `phi_coarse_prev`), sourced by the FULL restricted density (not a
    one-shot residual), and evolves via its OWN leapfrog dynamics across BullFrog steps exactly
    like the fine level does -- an independently-evolving, coarse-resolution shadow simulation of
    the SAME physics, not a discarded-after-use correction. The fine level is nudged toward this
    persistent coarse solution via `e_fine = prolongate(phi_coarse_new - restrict(phi_fine))`
    (the classical FAS correction: prolongate the CHANGE relative to the fine level's own
    restriction, not the raw coarse value).

    Returns (phi_next, phi_secondlast, phi_coarse_next, phi_coarse_secondlast, e_fine) -- a 5-tuple
    carrying BOTH levels' own persistent state plus the auxiliary correction needed for exact
    inversion (see `mg_fas_step_inverse`)."""
    delta_coarse_full = local_restrict(delta_res_fine, factor, half_width)
    phi_coarse_next, phi_coarse_secondlast = driver.field_subcycle(
        phi_coarse, phi_coarse_prev, delta_coarse_full, dx_coarse, deta_coarse, cs, tau_coarse, k_coarse)

    phi_fine_restricted = local_restrict(phi, factor, half_width)
    e_fine = prolongate(phi_coarse_next - phi_fine_restricted, factor, half_width, phi.shape)

    phi_c = phi + e_fine
    phi_prev_c = phi_prev + e_fine

    phi_next, phi_secondlast = driver.field_subcycle(phi_c, phi_prev_c, delta_res_fine, dx_fine,
                                                      deta_fine, cs, tau_fine, k_fine)
    return phi_next, phi_secondlast, phi_coarse_next, phi_coarse_secondlast, e_fine


def mg_fas_step_inverse(phi_next, phi_secondlast, phi_coarse_next, phi_coarse_secondlast, e_fine,
                        delta_res_fine, dx_fine, deta_fine, dx_coarse, deta_coarse, cs, tau_fine,
                        tau_coarse, factor, half_width, k_coarse, k_fine):
    """Exact algebraic inverse of `mg_fas_step`. Both levels' own leapfrog chains are inverted
    independently via `driver.field_subcycle(..., inverse=True)` (each individually exact, same
    mechanism as the plain hyperbolic solver); the additive fine-level correction is undone by
    subtracting the SUPPLIED `e_fine` (never recomputed -- recomputing it would need `phi` BEFORE
    the correction, which is exactly what inversion is solving for)."""
    phi_c, phi_prev_c = driver.field_subcycle(phi_next, phi_secondlast, delta_res_fine, dx_fine,
                                              deta_fine, cs, tau_fine, k_fine, inverse=True)
    phi = phi_c - e_fine
    phi_prev = phi_prev_c - e_fine

    delta_coarse_full = local_restrict(delta_res_fine, factor, half_width)
    phi_coarse, phi_coarse_prev = driver.field_subcycle(
        phi_coarse_next, phi_coarse_secondlast, delta_coarse_full, dx_coarse, deta_coarse, cs,
        tau_coarse, k_coarse, inverse=True)
    return phi, phi_prev, phi_coarse, phi_coarse_prev


def run_multigrid_fas(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                      n_bullfrog_steps, cs, tau_fine, tau_coarse, factor, half_width, k_fine,
                      k_coarse, n_vcycles_per_step, safety=0.9, dtype_num=64, worder=2,
                      check_momentum=True):
    """Same BullFrog loop as `run_multigrid`, but using `mg_fas_step` -- the coarse level's own
    (phi_coarse, phi_coarse_prev) is now PERSISTENT, warm-started once (via the same FFT-Poisson
    bootstrap as the fine level) and carried across every BullFrog step, not reset per V-cycle."""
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
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        for _ in range(n_vcycles_per_step):
            phi, phi_prev, phi_coarse, phi_coarse_prev, _e_fine = mg_fas_step(
                phi, phi_prev, phi_coarse, phi_coarse_prev, delta_actual, dx_fine, deta_fine,
                dx_coarse, deta_coarse, cs, tau_fine, tau_coarse, factor, half_width, k_coarse, k_fine)

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx_fine, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_multigrid_fas, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def run_multigrid_jacobi(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                         n_bullfrog_steps, cs, tau_fine, factor, half_width, omega, k_fine,
                         k_coarse, n_vcycles_per_step, safety=0.9, dtype_num=64, worder=2,
                         check_momentum=True):
    """Same BullFrog loop as `run_multigrid`, but using `mg_vcycle_step_jacobi` for the field
    relaxation instead of `mg_vcycle_step` (Jacobi coarse correction, fine level unchanged)."""
    dx_fine = boxsize / res_pm
    dx_coarse = dx_fine * factor
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    deta_fine = float(hyperbolic.max_stable_deta(dx_fine, cs, safety=safety))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)

    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)
    phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        for _ in range(n_vcycles_per_step):
            phi, phi_prev, _e_fine = mg_vcycle_step_jacobi(
                phi, phi_prev, delta_actual, dx_fine, deta_fine, dx_coarse,
                cs, tau_fine, factor, half_width, omega, k_coarse, k_fine)

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx_fine, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_multigrid_jacobi, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                  n_bullfrog_steps, cs, tau_fine, tau_coarse, factor, half_width, k_fine, k_coarse,
                  n_vcycles_per_step, safety=0.9, dtype_num=64, worder=2, check_momentum=True):
    """Same BullFrog drift-kick-drift loop and force channel as `driver.run_no_split`, but the
    per-BullFrog-step field relaxation is `n_vcycles_per_step` calls to `mg_vcycle_step` (total
    fine-level passes per BullFrog step = `n_vcycles_per_step * k_fine`, each V-cycle also paying
    `k_coarse` passes on a mesh with `(res_pm/factor)**3` cells) instead of `field_subcycle`'s own
    single-level `m_n[n]` (CFL-derived) passes. Deliberately does NOT try to cheat the fine level's
    own CFL bound (`deta_fine` is still `max_stable_deta(dx_fine, cs, safety)`, unavoidable for
    STABILITY, not just accuracy) -- the comparison this enables is fixed-elapsed-time-per-step
    accuracy at a REDUCED total fine-pass budget (`n_vcycles_per_step*k_fine < m_n[n]`), testing
    whether the coarse correction recovers accuracy that a plain, equally-truncated
    `field_subcycle(m=n_vcycles_per_step*k_fine)` would lose from being under-relaxed.
    """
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

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder)

        for _ in range(n_vcycles_per_step):
            phi, phi_prev, _e_fine = mg_vcycle_step(
                phi, phi_prev, delta_actual, dx_fine, deta_fine, dx_coarse, deta_coarse,
                cs, tau_fine, tau_coarse, factor, half_width, k_coarse, k_fine)

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx_fine, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_multigrid, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    rng = onp.random.default_rng(0)
    n = 48
    factor = 4
    half_width = 8
    dx_fine = 1.0
    dx_coarse = dx_fine * factor
    cs = 1.0
    tau = 0.3
    deta_fine = float(hyperbolic.max_stable_deta(dx_fine, cs, safety=0.9))
    deta_coarse = float(hyperbolic.max_stable_deta(dx_coarse, cs, safety=0.9))
    k_fine = 5
    k_coarse = 5

    phi0 = jnp.asarray(rng.normal(size=(n, n, n)))
    phi_prev0 = jnp.asarray(rng.normal(size=(n, n, n)))
    delta_res = jnp.asarray(rng.normal(size=(n, n, n)))
    delta_res = delta_res - jnp.mean(delta_res)   # matches hyperbolic.step's own zero-mode projection

    print("=== Test 1: degenerate case (k_coarse=0) must match plain field_subcycle exactly ===")
    phi_next_mg, phi_2last_mg, e_fine_deg = mg_vcycle_step(
        phi0, phi_prev0, delta_res, dx_fine, deta_fine, dx_coarse, deta_coarse,
        cs, tau, tau, factor, half_width, k_coarse=0, k_fine=k_fine)
    phi_next_ref, phi_2last_ref = driver.field_subcycle(phi0, phi_prev0, delta_res, dx_fine,
                                                        deta_fine, cs, tau, k_fine)
    print(f"  max|e_fine| (should be exactly 0) = {float(jnp.max(jnp.abs(e_fine_deg))):.3e}")
    print(f"  max|phi_next diff| = {float(jnp.max(jnp.abs(phi_next_mg - phi_next_ref))):.3e}")
    print(f"  max|phi_secondlast diff| = {float(jnp.max(jnp.abs(phi_2last_mg - phi_2last_ref))):.3e}")

    print("\n=== Test 2: exact bit-reversibility of the FULL V-cycle (k_coarse>0), ASYMMETRIC tau ===")
    tau_fine_t, tau_coarse_t = 0.9, 0.15
    phi_next, phi_2last, e_fine = mg_vcycle_step(
        phi0, phi_prev0, delta_res, dx_fine, deta_fine, dx_coarse, deta_coarse,
        cs, tau_fine_t, tau_coarse_t, factor, half_width, k_coarse=k_coarse, k_fine=k_fine)
    phi_rec, phi_prev_rec = mg_vcycle_step_inverse(
        phi_next, phi_2last, e_fine, delta_res, dx_fine, deta_fine, cs, tau_fine_t, k_fine)
    print(f"  |e_fine| norm (nonzero -> coarse correction is actually doing something) = "
         f"{float(jnp.linalg.norm(e_fine)):.4e}")
    rel_phi = float(jnp.linalg.norm(phi_rec - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev = float(jnp.linalg.norm(phi_prev_rec - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  rel error recovering phi      = {rel_phi:.3e}")
    print(f"  rel error recovering phi_prev = {rel_phi_prev:.3e}")
    assert rel_phi < 1e-12 and rel_phi_prev < 1e-12, "V-cycle is NOT exactly bit-reversible!"
    print("  PASS: V-cycle step is exactly bit-reversible.")

    print("\n=== Test 3: momentum conservation of the resulting force (mirrors kernelsplit's own gate) ===")
    from hyppm.operators import gradient
    from discodj.core.scatter_and_gather import gather
    boxsize = n * dx_fine
    n_part = n ** 3
    grid = onp.arange(n) * dx_fine
    qx, qy, qz = onp.meshgrid(grid, grid, grid, indexing="ij")
    pos = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3)) + 0.37 * dx_fine
    acc_grid = [-gradient(phi_next, dx_fine, axis=ax) for ax in range(3)]
    A = jnp.stack([gather(acc_grid[ax], pos, n_part_tot=n_part, res=n, boxsize=boxsize,
                          dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    mean_A = jnp.mean(A, axis=0)
    rms_A = jnp.sqrt(jnp.mean(A ** 2))
    ratio = float(jnp.linalg.norm(mean_A) / (rms_A + 1e-300))
    print(f"  |mean(A)|/RMS(A) = {ratio:.3e}")
    assert ratio < 1e-9, "momentum not conserved for the V-cycle's own force!"
    print("  PASS: momentum conserved to the same standard as every other force in this project.")

    print("\n=== Test 4: Jacobi-coarse-correction V-cycle -- reversibility REUSES "
         "mg_vcycle_step_inverse directly (Jacobi-agnostic: only ever subtracts stored e_fine) ===")
    omega = 1.0
    phi_next_j, phi_2last_j, e_fine_j = mg_vcycle_step_jacobi(
        phi0, phi_prev0, delta_res, dx_fine, deta_fine, dx_coarse,
        cs, tau_fine_t, factor, half_width, omega, k_coarse=k_coarse, k_fine=k_fine)
    phi_rec_j, phi_prev_rec_j = mg_vcycle_step_inverse(
        phi_next_j, phi_2last_j, e_fine_j, delta_res, dx_fine, deta_fine, cs, tau_fine_t, k_fine)
    print(f"  |e_fine| norm (Jacobi correction, nonzero -> doing something) = "
         f"{float(jnp.linalg.norm(e_fine_j)):.4e}")
    rel_phi_j = float(jnp.linalg.norm(phi_rec_j - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev_j = float(jnp.linalg.norm(phi_prev_rec_j - phi_prev0) / jnp.linalg.norm(phi_prev0))
    print(f"  rel error recovering phi      = {rel_phi_j:.3e}")
    print(f"  rel error recovering phi_prev = {rel_phi_prev_j:.3e}")
    assert rel_phi_j < 1e-12 and rel_phi_prev_j < 1e-12, "Jacobi V-cycle is NOT exactly bit-reversible!"
    print("  PASS: Jacobi-coarse-correction V-cycle is exactly bit-reversible too.")

    print("\n=== Test 5: Full Approximation Scheme -- persistent coarse state, own inverse ===")
    phi_coarse0 = jnp.asarray(rng.normal(size=(n // factor,) * 3))
    phi_coarse_prev0 = jnp.asarray(rng.normal(size=(n // factor,) * 3))
    tau_coarse_t2 = 0.2
    (phi_next_f, phi_2last_f, phi_coarse_next_f, phi_coarse_2last_f, e_fine_f) = mg_fas_step(
        phi0, phi_prev0, phi_coarse0, phi_coarse_prev0, delta_res, dx_fine, deta_fine, dx_coarse,
        deta_coarse, cs, tau_fine_t, tau_coarse_t2, factor, half_width, k_coarse=k_coarse, k_fine=k_fine)
    (phi_rec_f, phi_prev_rec_f, phi_coarse_rec_f, phi_coarse_prev_rec_f) = mg_fas_step_inverse(
        phi_next_f, phi_2last_f, phi_coarse_next_f, phi_coarse_2last_f, e_fine_f, delta_res,
        dx_fine, deta_fine, dx_coarse, deta_coarse, cs, tau_fine_t, tau_coarse_t2, factor,
        half_width, k_coarse=k_coarse, k_fine=k_fine)
    print(f"  |e_fine| norm (FAS correction, nonzero -> doing something) = "
         f"{float(jnp.linalg.norm(e_fine_f)):.4e}")
    rel_phi_f = float(jnp.linalg.norm(phi_rec_f - phi0) / jnp.linalg.norm(phi0))
    rel_phi_prev_f = float(jnp.linalg.norm(phi_prev_rec_f - phi_prev0) / jnp.linalg.norm(phi_prev0))
    rel_pc_f = float(jnp.linalg.norm(phi_coarse_rec_f - phi_coarse0) / jnp.linalg.norm(phi_coarse0))
    rel_pcp_f = float(jnp.linalg.norm(phi_coarse_prev_rec_f - phi_coarse_prev0) / jnp.linalg.norm(phi_coarse_prev0))
    print(f"  rel error recovering phi            = {rel_phi_f:.3e}")
    print(f"  rel error recovering phi_prev       = {rel_phi_prev_f:.3e}")
    print(f"  rel error recovering phi_coarse     = {rel_pc_f:.3e}")
    print(f"  rel error recovering phi_coarse_prev= {rel_pcp_f:.3e}")
    assert max(rel_phi_f, rel_phi_prev_f, rel_pc_f, rel_pcp_f) < 1e-12, "FAS step is NOT exactly bit-reversible!"
    print("  PASS: FAS step is exactly bit-reversible (both levels' persistent state recovered).")

    acc_grid_f = [-gradient(phi_next_f, dx_fine, axis=ax) for ax in range(3)]
    A_f = jnp.stack([gather(acc_grid_f[ax], pos, n_part_tot=n_part, res=n, boxsize=boxsize,
                            dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    ratio_f = float(jnp.linalg.norm(jnp.mean(A_f, axis=0)) / (jnp.sqrt(jnp.mean(A_f ** 2)) + 1e-300))
    print(f"  |mean(A)|/RMS(A) (FAS variant) = {ratio_f:.3e}")
    assert ratio_f < 1e-9, "momentum not conserved for the FAS V-cycle's own force!"
    print("  PASS: momentum conserved for the FAS variant too.")

    acc_grid_j = [-gradient(phi_next_j, dx_fine, axis=ax) for ax in range(3)]
    A_j = jnp.stack([gather(acc_grid_j[ax], pos, n_part_tot=n_part, res=n, boxsize=boxsize,
                            dtype_num=64, worder=2) for ax in range(3)], axis=-1)
    ratio_j = float(jnp.linalg.norm(jnp.mean(A_j, axis=0)) / (jnp.sqrt(jnp.mean(A_j ** 2)) + 1e-300))
    print(f"  |mean(A)|/RMS(A) (Jacobi variant) = {ratio_j:.3e}")
    assert ratio_j < 1e-9, "momentum not conserved for the Jacobi V-cycle's own force!"
    print("  PASS: momentum conserved for the Jacobi variant too.")
