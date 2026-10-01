"""Answers a direct follow-up question ("what is the NEW total Gpc-box wall time?") that the
Pallas-kernel investigation (`pallas_fused_gather.py` etc.) did not itself measure -- that
investigation benchmarked the gather/scatter OPERATIONS in isolation, never wired into a full
driver. This is a surgical duplicate of `run_no_split_production.py` (same math, same jit-wrapping,
same composite-ratio correction), with ONE change: `corrected_acceleration`'s 3 separate
`gather()` calls (one per force axis) are replaced by ONE call to `pallas_fused_gather.
fused_gather_multi` on the 3 force components stacked into a single (res_pm,res_pm,res_pm,3) mesh
-- exactly the operation `bench_pallas_fused_gather.py` measured as a 5.2x win in isolation.
`scatter` (density deposit) is left as DISCO-DJ's own -- the companion investigation found the
Pallas atomic-add scatter kernel gives no comparable speedup (best case ~0.99x, a wash), so
swapping it in here would add risk (a new, less-tested code path) for no expected benefit.

Verified via the SAME regression pattern `run_no_split_production.py`'s own `__main__` uses
(`apply_correction=False` must match `driver.run_no_split` exactly) before trusting any timing
number from this file.
"""
import functools

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from hyppm import driver, kernelsplit, hyperbolic
from hyppm.operators import apply_laplacian, gradient

from composite_ratio_refit_general import refit_composite_ratio
from pallas_fused_gather import fused_gather_multi


@functools.lru_cache(maxsize=32)
def _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                       worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2,
                       chunk_size, block_n):
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3
    assert worder == 2, "Pallas fused gather is CIC-only (worder=2)."

    def corrected_acceleration(phi, delta_res, x_mid):
        Ls = apply_laplacian(delta_res, dx)
        phi_corrected = c0 * phi + c1 * delta_res + c2 * Ls
        acc_grid = jnp.stack([-gradient(phi_corrected, dx, axis=ax) for ax in range(3)], axis=-1)
        return fused_gather_multi(acc_grid, x_mid, res_pm, boxsize, block_n=block_n)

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
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_no_split_pallas_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                              n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                              dtype_num=64, worder=2, check_momentum=True, apply_correction=True,
                              chunk_size=None, block_n=64):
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
                                     c0, c1, c2, chunk_size, block_n)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = jitted_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_pallas_fused, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    import time
    from discodj import DiscoDJ
    from hyppm import forcesplit
    from run_no_split_production import run_no_split_production

    print("=== Regression check vs run_no_split_production, tiny config ===")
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
    out_fused = run_no_split_pallas_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                          N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True,
                                          block_n=64)
    rel = float(jnp.linalg.norm(out_fused["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-10, "run_no_split_pallas_fused does NOT match run_no_split_production!"
    print("  PASS: matches run_no_split_production to high precision.")

    print("\n=== Momentum conservation ===")
    run_no_split_pallas_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                              N_P, cs=CS, tau=TAU, check_momentum=True, apply_correction=True, block_n=64)
    print("  PASS (assert_momentum_conserved did not raise).")
