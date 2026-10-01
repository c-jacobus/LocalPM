"""DESIGN_ladder_and_painting.md sec 6.3: the velocity-dispersion expansion.

    u(q)    = 1 + c1 dL + c2 (dL^2 - <dL^2>) + cs s^2
    sig_v^2 = sig0^2 * softplus(u) / softplus(1)

Three properties the design requires and that the implementation must not quietly break:
  * `sig_v(u=1) = sig0` EXACTLY -- hence dividing by `softplus(1)`, not by anything approximate;
  * `sig_v^2 > 0` for every field value, with no clamp -- a hard `max()` makes the objective
    piecewise-defined and reproduces the L-BFGS pathology this project has already diagnosed
    (skipped curvature updates, stalls at non-stationary points);
  * SMOOTH, so the gradient exists everywhere.

The operators are the ones the density bias already builds, at the same `R_L` -- no new fields.
"""
import jax.numpy as jnp

SOFTPLUS_1 = float(jnp.log1p(jnp.exp(1.0)))     # 1.3132616875182228


def softplus(x):
    """Numerically safe softplus: `log1p(exp(-|x|)) + max(x,0)`, exact for large |x| either way."""
    return jnp.log1p(jnp.exp(-jnp.abs(x))) + jnp.maximum(x, 0.0)


def sigma_v_lagrangian(ops, sigma0_kms, c1=0.0, c2=0.0, cs=0.0):
    """sig_v(q) in km/s on the Lagrangian grid, from the already-built HEFT operator fields."""
    u = 1.0 + c1 * ops["O_delta"] + c2 * ops["O_delta2"] + cs * ops["O_s2"]
    return sigma0_kms * jnp.sqrt(softplus(u) / SOFTPLUS_1)


def kms_to_mpch(sigma_kms, a, cosmo):
    """Comoving LOS smoothing length [Mpc/h] for a velocity dispersion [km/s].

    The redshift-space map is `x^s = x + v_par/(aH) n`, and with lengths in Mpc/h and
    `H0 = 100` in "km/s per Mpc/h" (the project-wide convention -- h cancels exactly), that is
    `v/(a * 100 * E(a))`."""
    return sigma_kms / (a * 100.0 * float(cosmo.E(a)))


def rsd_shift_from_pi(pi, a, cosmo):
    """Comoving redshift-space displacement [Mpc/h] from BullFrog canonical momentum.

    `heft_common.pi_to_velocity` gives `v_pec = a^2 H0 E(a) (dD/da) pi`; the RSD map divides by
    `aH = a H0 E(a)`, so the whole conversion collapses to a single scalar:

        x^s - x = (v.n/(aH)) n = a (dD/da) (pi.n) n

    No H0 and no E(a) survive -- worth stating, because it means the RSD amplitude here is set
    entirely by the growth rate, which is the quantity RSD is supposed to measure."""
    return pi * (a * float(cosmo.Dplusda(a)))
