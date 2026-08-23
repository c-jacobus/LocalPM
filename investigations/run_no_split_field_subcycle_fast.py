"""Wire the already-confirmed hoisted-zero-mode fix (`test_hoisted_zero_mode.py`) into a FULL
duplicate of `run_no_split_production.py`, and (task step 2) add a `field_subcycle_unroll`
parameter sweeping `jax.lax.scan`'s own `unroll` on top of it, to see whether either survives
contact with the real end-to-end driver (this project's own house rule, after the Pallas-gather
kernel's isolated 5.2x win turned into a 0.996x end-to-end no-op once wired into the real driver
because gather/scatter wasn't the bottleneck -- `field_subcycle` IS the bottleneck at production
scale, 99.7% of wall time per `profile_no_split_components.py`, so this is exactly the piece worth
checking end-to-end, not just in isolation).

`hyperbolic.step`'s own `_project_zero_mode(delta_res)` (a full-mesh `jnp.mean` reduction +
subtraction) runs INSIDE `field_subcycle`'s `jax.lax.scan` body every substep, even though
`delta_res` is a scan-invariant constant (frozen for the whole `field_subcycle` call). This module
hoists that reduction OUTSIDE the scan (computed once) and calls a duplicate of `hyperbolic.step`
that skips the now-redundant internal projection -- a pure algebraic no-op (delta_res never
changes across substeps, so pre-projecting it once is bit-identical to projecting it every time).

Structure: an exact copy of `run_no_split_production.py`'s `_build_jitted_loop`/
`run_no_split_production`, with ONLY the `field_subcycle` call swapped for
`field_subcycle_hoisted` (this file) and a new `unroll` parameter threaded through to
`jax.lax.scan`. Everything else (correction coefficients, chunk_size threading, momentum check)
is unchanged from `run_no_split_production.py` (not itself edited -- per instructions, that file
is read-only reference).
"""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, kernelsplit, hyperbolic
from hyppm.operators import apply_laplacian, gradient

from composite_ratio_refit_general import refit_composite_ratio

__all__ = ["step_no_projection", "field_subcycle_hoisted", "run_no_split_field_subcycle_fast"]


def step_no_projection(phi, phi_prev, delta_res_projected, dx, deta, cs, tau):
    """Exact duplicate of `hyperbolic.step` with `mu=0.0` hardcoded (field_subcycle's own only
    usage) and the internal `_project_zero_mode` call removed -- caller must pass an
    ALREADY-projected source. See `test_hoisted_zero_mode.py` for the isolated verification that
    this is a bit-identical no-op vs the original."""
    lphi = apply_laplacian(phi, dx)
    num = 2.0 * phi - (1.0 - 0.5 * tau * deta) * phi_prev + cs ** 2 * deta ** 2 * (lphi - delta_res_projected)
    phi_next = num / (1.0 + 0.5 * tau * deta)
    return phi_next, phi


def field_subcycle_hoisted(phi, phi_prev, delta_res, dx, deta, cs, tau, m, unroll=1):
    """Exact duplicate of `driver.field_subcycle` (forward-only; `inverse=True` is never used by
    any production driver, so it is deliberately NOT reproduced here -- see the reversibility
    check in the write-up, which uses the ORIGINAL `hyperbolic.step_inverse` unchanged, per the
    task's own explicit question about mixing conventions), with the mean-projection hoisted
    outside the scan and an explicit `unroll` passed through to `jax.lax.scan`.
    """
    delta_res_projected = delta_res - jnp.mean(delta_res)  # ONCE, not m times

    def body(carry, _):
        a, b = carry
        return step_no_projection(a, b, delta_res_projected, dx, deta, cs, tau), None

    (phi, phi_prev), _ = jax.lax.scan(body, (phi, phi_prev), None, length=m, unroll=unroll)
    return phi, phi_prev


@functools.lru_cache(maxsize=32)
def _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                       worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2,
                       chunk_size, unroll):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3

    def corrected_acceleration(phi, delta_res, x_mid):
        Ls = apply_laplacian(delta_res, dx)
        phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        acc_grid = [-gradient(phi_corrected, dx, axis=ax) for ax in range(3)]
        return jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
                                 dtype_num=dtype_num, worder=worder, chunk_size=chunk_size) for ax in range(3)], axis=-1)

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                         chunk_size=chunk_size)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi
        A_mid_first = None
        for n in range(n_bullfrog_steps):
            x_mid = x + ddrift1s[n] * pi
            mesh0 = jnp.zeros(shape, dtype=dtype)
            delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=dtype_num,
                                   worder=worder, chunk_size=chunk_size)
            phi, phi_prev = field_subcycle_hoisted(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau,
                                                   m_n[n], unroll=unroll)
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_no_split_field_subcycle_fast(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                                     n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                                     dtype_num=64, worder=2, check_momentum=True, apply_correction=True,
                                     chunk_size=None, unroll=1):
    """Exact duplicate of `run_no_split_production.run_no_split_production`, with
    `driver.field_subcycle` replaced by `field_subcycle_hoisted` (mean-projection hoisted out of
    the scan) and `jax.lax.scan`'s own `unroll` exposed. `unroll=1` reproduces the scan's default
    behavior exactly (just with the projection hoisted)."""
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

    if apply_correction:
        c = refit_composite_ratio(res_pm, boxsize)
        c0, c1, c2 = float(c[0]), float(c[1]), float(c[2])
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    jitted_loop = _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau,
                                     dtype_num, worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s,
                                     c0, c1, c2, chunk_size, unroll)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = jitted_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_field_subcycle_fast, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    import time
    from discodj import DiscoDJ
    from hyppm import forcesplit
    from run_no_split_production import run_no_split_production

    print("=== Regression check vs run_no_split_production (small config) ===")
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

    out_ref = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                      N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    out_fast = run_no_split_field_subcycle_fast(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                                N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True,
                                                unroll=1)
    rel = float(jnp.linalg.norm(out_fast["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-12, "Hoisted-projection driver does NOT match run_no_split_production!"
    print("  PASS: exact regression match.")

    print("\n=== unroll={2,4,8} correctness (must also match exactly -- unroll changes nothing math) ===")
    for u in (2, 4, 8):
        out_u = run_no_split_field_subcycle_fast(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                                 N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True,
                                                 unroll=u)
        rel_u = float(jnp.linalg.norm(out_u["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
        print(f"  unroll={u}: rel diff = {rel_u:.3e}")
        assert rel_u < 1e-12, f"unroll={u} changed the result!"
    print("  PASS: unroll is a correctness no-op at every value tested.")

    print("\n=== Momentum conservation, corrected + hoisted + jit ===")
    run_no_split_field_subcycle_fast(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                     N_P, cs=CS, tau=TAU, check_momentum=True, apply_correction=True, unroll=1)
    print("  PASS (assert_momentum_conserved did not raise).")
