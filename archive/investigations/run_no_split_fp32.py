"""Idea #5: float32 field solve. `driver.run_no_split` ALREADY exposes `dtype_num` -- but
`dtype_num=32` silently BREAKS (a real bug, found and fixed here, not glossed over):
`subcycle_counts` returns `deta_actual = d_etas / m_n`, a plain NUMPY (not JAX) float64 array, so
`deta_n[n]` passed into `field_subcycle`/`hyperbolic.step` is a `numpy.float64` SCALAR. Under JAX's
type-promotion rules (with `JAX_ENABLE_X64=1`), an explicitly-typed `numpy.float64` scalar forces
float64 promotion when combined with a float32 array -- UNLIKE a plain Python `float`, which is
"weakly typed" and adapts to whatever array it's combined with. `cs**2 * deta**2 * (...)` inside
`hyperbolic.step` therefore silently promotes the whole substep back to float64, and `jax.lax.scan`
then throws a carry-dtype-mismatch error (float32 in, float64 out) -- caught immediately by JAX's
own type checking, not a silent correctness bug, but it means `dtype_num=32` was simply never
actually exercised before. Fix: cast `deta_n[n]` (and `tau`, `cs` for good measure) to plain Python
`float(...)` before passing them in -- weakly-typed, adapts correctly to the array's own dtype.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from hyppm import driver, kernelsplit, hyperbolic


def run_no_split_fp32(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                      n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                      dtype_num=64, worder=2, check_momentum=True):
    """Exact duplicate of `driver.run_no_split`'s own loop, with the ONE fix: `deta_n[n]` (and
    `tau`, `cs`) explicitly cast to plain Python `float` before use, so float32 dtype_num actually
    stays in float32 throughout instead of silently promoting to float64 mid-loop."""
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

    if tau is None:
        if k_split_hint is None:
            raise ValueError("Must supply either tau or k_split_hint (to set critical damping).")
        tau = float(hyperbolic.critical_damping(cs, k_split_hint))
    tau = float(tau)
    cs = float(cs)

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=safety)
    deta_n = [float(d) for d in deta_n]   # THE FIX -- plain Python float, not numpy.float64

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

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, boxsize, res_pm,
                                                     dtype_num=dtype_num, worder=worder)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, tol=1e-4 if dtype_num == 32 else 1e-10,
                                                  label=f"run_no_split_fp32 dtype_num={dtype_num}, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    print("=== Regression check: dtype_num=64 must match driver.run_no_split bit-for-bit ===")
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
    out_dup = run_no_split_fp32(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                N_P, cs=CS, tau=TAU, check_momentum=False, dtype_num=64)
    rel = float(jnp.linalg.norm(out_dup["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-13, "Duplicate driver does NOT match run_no_split at dtype_num=64!"
    print("  PASS.")

    print("\n=== Now try dtype_num=32 (this is what crashed in driver.run_no_split unmodified) ===")
    out32 = run_no_split_fp32(cosmo, q.astype(jnp.float32), grad_phi_ini.astype(jnp.float32),
                              grad_inv_mu2.astype(jnp.float32), BOXSIZE, RES_PM, A_INI, A_END,
                              N_P, cs=CS, tau=TAU, check_momentum=True, dtype_num=32)
    print("  PASS: dtype_num=32 ran to completion with the fix (momentum check included).")
