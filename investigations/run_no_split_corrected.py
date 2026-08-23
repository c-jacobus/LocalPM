"""Idea #1 (user's architecture-discussion follow-up), full dynamical implementation: a local
polynomial correction for the u*cot(u) FD-vs-spectral composite-ratio systematic, applied to
`driver.run_no_split`'s own force channel. Duplicates `run_no_split`'s structure (never edit
validated `hyppm/` core files) with ONE change: the force is computed from a CORRECTED field
`phi_corrected = c0*phi + c1*s + c2*L(s) + c3*S4op(phi)` instead of `phi` directly, where:
  - s = delta_res (the source, already computed every step -- free reuse)
  - L(s) = apply_laplacian(s, dx) (ONE extra stencil application on the SOURCE, once per
    BullFrog step, not per substep -- cheap)
  - S4op(phi) = (dx**4/16) * sum_axis L_axis(L_axis(phi, dx, axis)) where L_axis is the AXIS-ONLY
    1D discrete Laplacian (roll+roll-2, that axis alone) applied TWICE along the same axis --
    the real-space stencil equivalent of the second invariant S4=sum_i sin^4(k_i*dx/2), needed
    because a lambda_disc-only polynomial (which only sees the ISOTROPIC combination of the 3
    axes) cannot correct the axis-aligned-mode anisotropy that dominates the worst-mode residual
    (confirmed directly, `composite_ratio_fit.py`: degree-3-in-lambda-alone gives NO improvement
    over degree-2, while adding S4 cuts the worst-mode linear-theory residual from 12.3% to 2.0%).
    6 stencil ops on phi itself (2 per axis x 3 axes) -- still a purely local, no-FFT operation,
    just not quite as free as the lambda/lambda^2 terms (which reuse the already-available source).

Momentum conservation is preserved by the SAME argument as the uncorrected force: phi_corrected is
a LINEAR combination of symmetric (density/potential-like) fields, gradient (D1) is antisymmetric,
CIC deposit/gather is the same adjoint pair used everywhere else -- verified directly, not just
assumed (see `check_momentum` below).
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, hyperbolic, kernelsplit
from hyppm.operators import apply_laplacian, gradient

# Fitted coefficients (composite_ratio_fit.py, RES_PM=192/BOXSIZE=1000, degree-2 lambda + S4):
C0, C1, C2, C3 = 1.002797, -1.1063, -24.917, 1.2324

# REFIT (per user's own diagnosis): target=1/T_3D(k) for k<=0.18 (linear theory validated),
# target=1.0 for k>=0.35 (T_3D diverges from the measured dynamical ratio above k~0.18; the true
# high-k deficit has flattened, not diverged, so extrapolating T_3D there injects spurious
# high-k force), smooth blend between. Lambda-only (no S4 -- S4 "doubles down" on the one place
# (axis-aligned k~k_Nyq/2) the target shouldn't be trusted, per the same diagnosis). c0 PINNED at
# 1.0 (known exactly at lambda=0, not left to an unconstrained fit -- an unpinned 3-parameter fit
# gave c0=0.982, a spurious near-uniform bias that regressed k<0.1 -- see RESULTS.md).
C0_REFIT, C1_REFIT, C2_REFIT, C3_REFIT = 1.0, -2.466254, -26.19797, 0.0


def laplacian_1axis(phi, dx, axis):
    """Axis-only 1D discrete Laplacian: (phi[i+1] - 2*phi[i] + phi[i-1])/dx^2 along ONE axis,
    periodic wrap. The real-space stencil for lambda_1d_i(k_i) = -(4/dx^2)*sin^2(k_i*dx/2)."""
    return (jnp.roll(phi, -1, axis=axis) + jnp.roll(phi, 1, axis=axis) - 2.0 * phi) / dx ** 2


def s4_operator(phi, dx):
    """Real-space stencil for S4 = sum_i sin^4(k_i*dx/2) acting on phi: (dx^4/16) * sum_axis
    L_axis(L_axis(phi)) -- applying each axis's own 1D Laplacian TWICE (squaring the eigenvalue,
    not the field), summed over the 3 axes."""
    total = jnp.zeros_like(phi)
    for axis in range(phi.ndim):
        l1 = laplacian_1axis(phi, dx, axis)
        total = total + laplacian_1axis(l1, dx, axis)
    return (dx ** 4 / 16.0) * total


def corrected_acceleration(phi, delta_res, x_mid, dx, boxsize, res_pm, n_part_tot,
                           dtype_num=64, worder=2, c0=C0, c1=C1, c2=C2, c3=C3):
    """Corrected force channel: gradient of the polynomial-corrected field, CIC-gathered."""
    Ls = apply_laplacian(delta_res, dx)
    s4 = s4_operator(phi, dx)
    phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls + c3 * s4
    acc_grid = [-gradient(phi_corrected, dx, axis=ax) for ax in range(3)]
    return jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                             dtype_num=dtype_num, worder=worder) for ax in range(3)], axis=-1)


def run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                           n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                           dtype_num=64, worder=2, check_momentum=True,
                           c0=C0, c1=C1, c2=C2, c3=C3, apply_correction=True):
    """Duplicate of `driver.run_no_split`'s exact BullFrog loop, with the force channel replaced
    by `corrected_acceleration`. `apply_correction=False` reproduces the UNCORRECTED force exactly
    (c0=1,c1=c2=c3=0 -- a regression check that this duplicate matches run_no_split bit-for-bit
    when the correction is disabled)."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)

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

        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])

        if apply_correction:
            A_mid = corrected_acceleration(phi, delta_actual, x_mid, dx, boxsize, res_pm, n_part_tot,
                                          dtype_num=dtype_num, worder=worder, c0=c0, c1=c1, c2=c2, c3=c3)
        else:
            A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, boxsize, res_pm,
                                                         dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split_corrected, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    print("=== Regression check: apply_correction=False must match driver.run_no_split exactly ===")
    from discodj import DiscoDJ
    from hyppm import forcesplit

    RES, RES_PM, BOXSIZE = 64, 48, 250.0
    Z_INIT, N_P, SEED = 49.0, 3, 0
    A_INI, A_END = 1.0 / (1.0 + Z_INIT), 1.0
    COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
    CS = 1.0
    K_F = 2 * onp.pi / BOXSIZE
    TAU = float(hyperbolic.critical_damping(CS, K_F))

    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini, grad_inv_mu2 = jnp.asarray(grad_phi_ini).reshape(-1, 3), jnp.asarray(grad_inv_mu2).reshape(-1, 3)

    out_ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=TAU, check_momentum=False)
    out_dup = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                     N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=False)
    rel = float(jnp.linalg.norm(out_dup["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-13, "Duplicate driver does NOT match run_no_split when correction is disabled!"
    print("  PASS: duplicate driver is an exact regression match.")

    print("\n=== Momentum conservation of the CORRECTED force ===")
    out_corr = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                      N_P, cs=CS, tau=TAU, check_momentum=True, apply_correction=True)
    print("  PASS (assert_momentum_conserved did not raise).")
