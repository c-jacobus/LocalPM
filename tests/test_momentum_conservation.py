"""Standing momentum-conservation test (RESULTS.md, "eleventh session", sequence step 3): the mean
force over all particles must vanish (translation invariance) in a periodic box, for ANY force
computation used in production. This is the check that caught the (parked) staggered-gradient
Fix 2A's defect -- its mean force was ~1e-5 x RMS, not exact, while every force config actually
shipped to production is exact to ~1e-17-1e-18. Runs once per force config, at the first BullFrog
step (cheap; momentum conservation is a property of the FORCE COMPUTATION itself, not something
that could pass at step 0 and fail later).
"""
import os
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import pytest
from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, kernelsplit

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)


def _build_dj():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    return (dj.with_timetables()
              .with_linear_ps(transfer_function="Eisenstein-Hu")
              .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
              .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))


def _first_step_force(force_fn):
    """force_fn(delta_actual, x_mid, dx) -> A_mid, for the FIRST BullFrog step only."""
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    ddrift1_0 = float(schedule["ddrift1"][0])
    x_mid = x0 + ddrift1_0 * pi0
    dx = BOXSIZE / RES_PM
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    return force_fn(delta_actual, x_mid, dx, n_part_tot)


def test_momentum_conserved_matched():
    """Production default: long_range_force_matched (D1_symbol gradient, lambda_disc Laplacian)."""
    mu = 1.0 / (4.0 * (BOXSIZE / RES_PM))

    def force_fn(delta_actual, x_mid, dx, n_part_tot):
        return kernelsplit.long_range_force_matched(delta_actual, BOXSIZE, dx, mu, x_mid, RES_PM, n_part_tot)

    A_long = _first_step_force(force_fn)
    kernelsplit.assert_momentum_conserved(A_long, tol=1e-10, label="long_range_force_matched")


def test_momentum_conserved_screened():
    """Reference config: long_range_force_screened (order-4 spectral gradient, lambda_disc Laplacian)."""
    mu = 1.0 / (4.0 * (BOXSIZE / RES_PM))

    def force_fn(delta_actual, x_mid, dx, n_part_tot):
        return kernelsplit.long_range_force_screened(delta_actual, BOXSIZE, dx, mu, x_mid, RES_PM, n_part_tot)

    A_long = _first_step_force(force_fn)
    kernelsplit.assert_momentum_conserved(A_long, tol=1e-10, label="long_range_force_screened")


def test_momentum_conserved_gaussian():
    """Reference config: long_range_force (Gaussian split, order-4 spectral gradient)."""
    rs = 4.0 * (BOXSIZE / RES_PM)

    def force_fn(delta_actual, x_mid, dx, n_part_tot):
        return kernelsplit.long_range_force(delta_actual, BOXSIZE, rs, x_mid, RES_PM, n_part_tot)

    A_long = _first_step_force(force_fn)
    kernelsplit.assert_momentum_conserved(A_long, tol=1e-10, label="long_range_force (Gaussian)")


def test_momentum_conserved_no_split():
    """`driver.run_no_split` (RESULTS.md, "fourteenth session" -- cs=c, no force split at all):
    checks momentum conservation via its own internal `check_momentum=True` (default), which
    asserts at the first BullFrog step -- same mechanism the short channel always relied on
    (symmetric discrete Laplacian, antisymmetric D1 gradient, deposit/gather adjoint at ONE
    resolution; no restriction operator in this architecture to break the adjoint pairing).
    Single BullFrog step is enough (momentum conservation is a property of the force computation
    itself, not something that could pass at step 0 and fail later)."""
    from hyppm import hyperbolic
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)

    cs = 1.0
    k_f = 2 * jnp.pi / BOXSIZE
    tau = hyperbolic.critical_damping(cs, float(k_f))
    driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                        A_INI, A_END, N_P, cs=cs, tau=tau, check_momentum=True)


def test_momentum_conserved_telescoped():
    """Coarse-mesh telescoped long channel -- SUPERSEDED (RESULTS.md, "fifteenth session"), moved
    to `hyppm/attic/telescoped_long_channel.py`, kept in case Claim B (memory retirement, needs
    cs<<c) is revisited. This is the test that originally caught a real ~1e-4 momentum defect in
    an earlier version of `long_range_force_telescoped` (gathering directly at each band's own
    coarse mesh, implicitly assuming a direct CIC deposit there rather than the actual
    `local_restrict`-restricted density). Fixed by prolongating each band's force field back to
    the fine mesh (the exact adjoint of the restriction steps that built its density) before
    gathering -- this test guards against a regression back to the broken version."""
    from hyppm.attic import telescoped_long_channel
    mu_1 = 1.0 / (4.0 * (BOXSIZE / RES_PM))
    mu_0 = mu_1 / 4.0

    def force_fn(delta_actual, x_mid, dx, n_part_tot):
        return telescoped_long_channel.long_range_force_telescoped(
            delta_actual, BOXSIZE, mu_1, mu_0, 4, 4, 24, x_mid, RES_PM, n_part_tot)

    A_long = _first_step_force(force_fn)
    kernelsplit.assert_momentum_conserved(A_long, tol=1e-10, label="long_range_force_telescoped")


if __name__ == "__main__":
    test_momentum_conserved_matched()
    test_momentum_conserved_screened()
    test_momentum_conserved_gaussian()
    test_momentum_conserved_no_split()
    test_momentum_conserved_telescoped()
    print("PASS")
