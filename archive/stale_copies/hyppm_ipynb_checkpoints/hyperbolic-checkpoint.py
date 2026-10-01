"""Damped-leapfrog field solver for the residual potential (DESIGN.md sec 4, 5).

Field equation (comoving units, conformal time eta in h^-1 Mpc, c = 1,
DISCO-DJ normalisation grad^2 phi = delta):

    d^2_eta phi + tau d_eta phi = cs^2 (grad^2 phi - delta_res)

which is the damped/telegraph form; its steady state recovers the ordinary
Poisson equation grad^2 phi = delta_res. Discretised:

    phi^{m+1} = [2 phi^m - (1 - tau*deta/2) phi^{m-1}
                 + cs^2 deta^2 (L phi^m - delta_res^m)] / (1 + tau*deta/2)

State is the pair (phi, phi_prev) (equivalently (phi_m, phi_{m-1})). step()
and step_inverse() are pure, jit/scan-able, and are exact algebraic inverses
of one another (to floating-point precision) -- this is what Gate D tests.
"""
import jax.numpy as jnp

from .operators import apply_laplacian, lambda_max

__all__ = ["step", "step_inverse", "step_no_projection", "step_inverse_no_projection",
          "max_stable_deta", "critical_damping"]


def _project_zero_mode(delta_res):
    """Remove the mean of the source every field step.

    Without this, d^2_eta <phi> = -cs^2 <delta_res> integrates up as eta^2
    (DESIGN.md sec 5) -- the mean is unphysical residual-CIC shot noise, not
    a real large-scale mode, since the true zero mode is fixed by the
    analytic 2LPT term.
    """
    return delta_res - jnp.mean(delta_res)


def step_no_projection(phi, phi_prev, delta_res_projected, dx, deta, cs, tau, mu=0.0):
    """Same recursion as `step()`, but the caller must pass an ALREADY zero-mode-projected
    `delta_res_projected` -- exists for callers that invoke `step` repeatedly with a FROZEN
    source (`driver.field_subcycle`'s own substep loop, where `delta_res` never changes across
    `m` substeps) so they can project once and reuse, instead of redundantly recomputing the same
    full-mesh mean reduction every substep. A pure, exact no-op vs projecting inside every call
    (verified: `investigations/test_hoisted_zero_mode.py`, `0.0` relative difference) -- gave a
    real, verified 1.83x END-TO-END speedup at production resolution once wired into
    `field_subcycle` (RESULTS.md, "field_subcycle is now the pipeline's own bottleneck"), because
    `field_subcycle` is 99.7% of wall time at production scale and this reduction was being paid
    `m` times (`m` in the thousands at production resolution) instead of once.
    """
    lphi = apply_laplacian(phi, dx) - mu ** 2 * phi
    num = 2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev + cs ** 2 * deta ** 2 * (lphi - delta_res_projected)
    phi_next = num / (1.0 + 0.5 * tau * deta)
    return phi_next, phi


def step(phi, phi_prev, delta_res, dx, deta, cs, tau, mu=0.0):
    """One damped-leapfrog field substep: (phi^m, phi^{m-1}) -> (phi^{m+1}, phi^m).

    :param phi: phi^m
    :param phi_prev: phi^{m-1}
    :param delta_res: residual density source delta_res^m (mean-projected internally)
    :param dx: mesh spacing
    :param deta: field substep in conformal time
    :param cs: solver wave speed
    :param tau: damping coefficient (0. for the undamped ablation, DESIGN.md sec 5)
    :param mu: optional screening mass (0. by default -- exactly the original ordinary-Poisson
        steady state). mu > 0 adds a -mu^2 phi reaction term, so the steady state solves the
        screened/Helmholtz equation grad^2 phi - mu^2 phi = delta_res instead (P2, "screened
        kernels" -- exact local inverse of (-grad^2 + mu^2), unlike the Gaussian range-split
        filter, which the local relaxation can only approximate). Purely additive: mu=0.0
        reproduces the original step() bit-for-bit (the -mu^2*phi term vanishes exactly).
    :return: (phi_next, phi) i.e. (phi^{m+1}, phi^m)
    """
    return step_no_projection(phi, phi_prev, _project_zero_mode(delta_res), dx, deta, cs, tau, mu=mu)


def step_inverse_no_projection(phi_next, phi, delta_res_projected, dx, deta, cs, tau, mu=0.0):
    """Exact algebraic inverse of `step_no_projection()` -- see that function's own docstring for
    why this variant (accepting an already-projected source) exists."""
    lphi = apply_laplacian(phi, dx) - mu ** 2 * phi
    rhs = 2.0 * phi + cs ** 2 * deta ** 2 * (lphi - delta_res_projected) - (1.0 + 0.5 * tau * deta) * phi_next
    phi_prev = rhs / (1.0 - 0.5 * tau * deta)
    return phi, phi_prev


def step_inverse(phi_next, phi, delta_res, dx, deta, cs, tau, mu=0.0):
    """Exact algebraic inverse of step(): (phi^{m+1}, phi^m) -> (phi^m, phi^{m-1}).

    :param phi_next: phi^{m+1}
    :param phi: phi^m
    :param delta_res: the SAME residual source passed to the forward step() call
    :param dx: mesh spacing
    :param deta: field substep in conformal time
    :param cs: solver wave speed
    :param tau: damping coefficient
    :param mu: screening mass, see step() -- must match the forward call being inverted
    :return: (phi, phi_prev) i.e. (phi^m, phi^{m-1})
    """
    return step_inverse_no_projection(phi_next, phi, _project_zero_mode(delta_res), dx, deta, cs, tau, mu=mu)


def max_stable_deta(dx, cs, safety=0.9):
    """CFL-stable field substep size (DESIGN.md sec 5).

    Stability requires cs^2 deta^2 lambda_max(L) <= 4, i.e.
    deta <= dx / (sqrt(3) * cs); apply a safety factor on top.
    """
    return safety * 2.0 / (cs * jnp.sqrt(lambda_max(dx)))


def critical_damping(cs, k_split):
    """Default damping tau = 2 cs k_split: critical damping of the slowest residual mode (DESIGN.md sec 5)."""
    return 2.0 * cs * k_split
