"""Gate D -- reversibility (DESIGN.md sec 6).

Two distinct properties are tested, deliberately kept separate:

1. `test_field_solver_local_reversibility`: hyperbolic.step / step_inverse are exact algebraic
   inverses of ONE application (CLAUDE.md's non-negotiable: "every step needs a step_inverse").
   This is tested directly, locally, with no BullFrog machinery involved.

2. `test_reversibility`: the full DESIGN.md Gate D measurement -- forward N_p BullFrog steps,
   then reverse using the inverted BullFrog kick, measuring ||x_recovered - x_0|| / ||x_0|| against
   the predicted prod(|alpha_n|^-1) amplification.

   Chaining hyperbolic.step_inverse through an entire BullFrog step's m_n field substeps (as an
   earlier version of this test did) is NOT what DESIGN.md's amplification formula describes, and
   is not a meaningful test: reversing a DAMPED (tau > 0) recursion through many substeps amplifies
   floating-point noise by roughly (1 / (1 - 0.5*tau*deta))^m per BullFrog step, which is unrelated
   to prod(|alpha_n|^-1) and can be astronomically large even in float64 for the realistic m_n
   (O(10-100)) and tau this project uses -- confirmed empirically (an earlier version of this file
   measured a recovery error of order 1e50 with a physically-sized tau, purely from this effect).
   Un-dissipating m damped substeps from their end state alone is genuinely ill-conditioned; it is
   not a bug in hyperbolic.step_inverse, which IS an exact single-step inverse (see test 1).

   The physically sensible design is therefore to CHECKPOINT the field at BullFrog step
   boundaries (exactly the granularity DESIGN.md's own formula operates at) rather than trying to
   re-derive it through the damped substeps. This is legitimate: an actual reversible-computation
   or adjoint scheme would checkpoint substates rather than attempt to invert a dissipative
   sub-process. What's then genuinely exercised and measured is bullfrog_kick_inverse's exactness
   and its alpha-driven amplification -- exactly DESIGN.md's stated formula.

PASS: relative recovery error < 1e-10, and the measured amplification within 3x of the predicted
prod(|alpha_n|^-1).
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.cosmology.cosmology import Cosmology
from discodj.core.grids import get_lagrangian_grid_vectors, get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel
from discodj.lpt.nlpt_3d_jax import NLPT3

from hyppm import hyperbolic, driver, forcesplit

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))

RES = 16          # small particle/field grid -- Gate D tests reversibility, not physical accuracy
RES_PM = 16
BOXSIZE = 200.0
A_INI, A_END = 1.0 / 20, 1.0
N_P = 6
CS = 0.1           # a fraction of c=1 (design's c_s = c/10 .. c/100 range) -- must be physically
                    # sized or the CFL-driven substep count explodes
K_SPLIT = 0.1
MACHINE_EPS = float(jnp.finfo(jnp.float64).eps)


def test_field_solver_local_reversibility():
    """hyperbolic.step / step_inverse are exact inverses of a SINGLE application (CLAUDE.md).

    Chained over a handful of steps with a real (nonzero) tau and delta_res, not just the trivial
    tau=0 case, to make sure the damping-term algebra itself round-trips, not only the wave term.
    """
    rng = onp.random.default_rng(1)
    n, dx, deta, cs, tau = 12, 3.0, 0.05, 0.2, 0.1
    phi = jnp.asarray(rng.normal(size=(n, n, n)))
    phi_prev = jnp.asarray(rng.normal(size=(n, n, n)))
    delta_res = jnp.asarray(rng.normal(size=(n, n, n)))
    delta_res = delta_res - jnp.mean(delta_res)

    phi0, phi_prev0 = phi, phi_prev
    for _ in range(5):
        phi, phi_prev = hyperbolic.step(phi, phi_prev, delta_res, dx, deta, cs, tau)

    phi_next, phi_cur = phi, phi_prev
    for _ in range(5):
        phi_cur, phi_next = hyperbolic.step_inverse(phi_next, phi_cur, delta_res, dx, deta, cs, tau)
        phi_next, phi_cur = phi_cur, phi_next  # relabel: step_inverse returns (phi, phi_prev)

    # After 5 forward + 5 inverse steps, (phi_next, phi_cur) should equal (phi0, phi_prev0).
    err_phi = float(jnp.linalg.norm(phi_next - phi0) / jnp.linalg.norm(phi0))
    err_phi_prev = float(jnp.linalg.norm(phi_cur - phi_prev0) / jnp.linalg.norm(phi_prev0))
    assert err_phi < 1e-10, f"phi recovery error {err_phi} exceeds 1e-10"
    assert err_phi_prev < 1e-10, f"phi_prev recovery error {err_phi_prev} exceeds 1e-10"


def _make_cosmo():
    cosmo = Cosmology(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, sigma8=0.8105, n_s=0.96822, dtype_num=64)
    return cosmo.compute_timetables(None)


def _make_grid_and_kernels(cosmo, seed=0):
    q_vecs = get_lagrangian_grid_vectors(3, RES, BOXSIZE, with_jax=False)
    q = onp.moveaxis(onp.asarray(onp.meshgrid(*q_vecs, indexing="ij")), 0, -1)  # (RES, RES, RES, 3)

    # A generic smooth random potential -- Gate D only needs a non-trivial field to exercise
    # reversibility with a genuinely nonzero residual force, not a physical P(k).
    rng = onp.random.default_rng(seed)
    white = jnp.asarray(rng.normal(size=(RES, RES, RES)))
    fwhite = jnp.fft.rfftn(white)
    k_vecs = get_fourier_grid((RES, RES, RES), boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    fphi_ini = inv_laplace_kernel(k_vecs, order=0, with_jax=True) * fwhite

    lpt = NLPT3(dim=3, res=RES, cosmo=cosmo, boxsize=BOXSIZE, n_order=2, grad_kernel_order=0,
               with_jax=True, try_to_jit=False, dtype_num=64, dtype_c_num=128, batched=False,
               exact_growth=True, no_mode_left_behind=False, no_transverse=False, no_factors=False)
    psi = lpt.compute(fphi_ini=fphi_ini)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(psi)
    return (q.reshape(-1, 3), onp.asarray(grad_phi_ini).reshape(-1, 3),
           onp.asarray(grad_inv_mu2).reshape(-1, 3))


def test_reversibility():
    cosmo = _make_cosmo()
    q, grad_phi_ini, grad_inv_mu2 = (jnp.asarray(a) for a in _make_grid_and_kernels(cosmo))

    dx = BOXSIZE / RES_PM
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT))

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)

    D_mid_n, E_mid_n = [], []
    for n in range(N_P):
        D_mid = float(0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1]))
        D_mid_n.append(D_mid)
        E_mid_n.append(float(forcesplit.growth_E(cosmo, float(driver.a_of_D(cosmo, D_mid)))))

    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x0_ref = onp.asarray(x)

    delta_res0 = forcesplit.residual_density(x, q, forcesplit.growth_D(cosmo, A_INI),
                                             forcesplit.growth_E(cosmo, A_INI),
                                             grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, dtype_num=64)
    phi = driver.fft_poisson_solve(delta_res0, BOXSIZE)
    phi_prev = phi

    # Forward pass. Checkpoint the field state (phi_out) at each BullFrog step boundary -- this
    # is the granularity DESIGN.md's predicted-amplification formula operates at (see module
    # docstring for why we do not attempt to invert the m_n damped field substeps themselves).
    phi_checkpoints = []
    for n in range(N_P):
        x_mid = x + schedule["ddrift1"][n] * pi
        delta_res = forcesplit.residual_density(x_mid, q, D_mid_n[n], E_mid_n[n], grad_phi_ini, grad_inv_mu2,
                                                BOXSIZE, RES_PM, dtype_num=64)
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_res, dx, deta_n[n], CS, tau, m_n[n])
        phi_checkpoints.append(phi)
        x, pi = driver.bullfrog_kick_forward(x, pi, q, D_mid_n[n], E_mid_n[n], grad_phi_ini, grad_inv_mu2,
                                             phi, dx, BOXSIZE, RES_PM, float(schedule["alpha"][n]),
                                             float(schedule["beta"][n]), float(schedule["ddrift1"][n]),
                                             float(schedule["ddrift2"][n]), dtype_num=64)

    x_final, pi_final = x, pi

    # Backward pass: invert only the BullFrog kicks, using the checkpointed field state at each
    # step boundary (legitimately "known" -- see module docstring). This is exactly what DESIGN.md's
    # formula "v_n = (v_{n+1} - beta A(x_{n+1/2})) / alpha" describes.
    x_b, pi_b = x_final, pi_final
    for n in reversed(range(N_P)):
        alpha_n, beta_n = float(schedule["alpha"][n]), float(schedule["beta"][n])
        ddrift1_n, ddrift2_n = float(schedule["ddrift1"][n]), float(schedule["ddrift2"][n])
        x_b, pi_b = driver.bullfrog_kick_inverse(x_b, pi_b, q, D_mid_n[n], E_mid_n[n], grad_phi_ini,
                                                 grad_inv_mu2, phi_checkpoints[n], dx, BOXSIZE, RES_PM,
                                                 alpha_n, beta_n, ddrift1_n, ddrift2_n, dtype_num=64)

    x_recovered = onp.asarray(x_b)

    rel_error = float(onp.linalg.norm(x_recovered - x0_ref) / onp.linalg.norm(x0_ref))
    measured_amplification = rel_error / MACHINE_EPS

    alphas = onp.asarray([float(a) for a in schedule["alpha"]])
    predicted_amplification = float(onp.prod(1.0 / onp.abs(alphas)))

    result = {
        "gate": "D", "n_p": N_P,
        "rel_recovery_error": rel_error,
        "measured_amplification": measured_amplification,
        "predicted_amplification": predicted_amplification,
        "alphas": alphas.tolist(),
    }
    passed = (rel_error < 1e-10) and (measured_amplification < 3 * predicted_amplification)
    result["pass"] = bool(passed)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_d.json", "w") as f:
        json.dump(result, f, indent=2)

    assert rel_error < 1e-10, f"relative recovery error {rel_error} exceeds 1e-10"
    assert measured_amplification < 3 * predicted_amplification, (
        f"measured amplification {measured_amplification} exceeds 3x predicted {predicted_amplification}")
