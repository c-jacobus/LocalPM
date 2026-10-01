"""Surgical fork of `run_no_split_production.py`, per the user's own explicit follow-up to the
speedup survey: `corrected_acceleration` currently calls `scatter` once (density deposit) then
`gather` three times (one per force component) at the SAME particle positions (`x_mid`) --  each
of those 4 calls independently recomputes the SAME CIC neighbor-cell indices and kernel weights
from `x_mid` (`discodj.core.scatter_and_gather.scatter_or_gather_core`'s own position->grid-space
conversion, floor, 8-neighbor stencil, `cic_kernel` weight product, periodic wrap). This driver
computes those weights ONCE per BullFrog step (`fused_scatter_gather.compute_cic_weights`) and
reuses them for the scatter AND a single fused 3-channel gather
(`fused_scatter_gather.gather_multi_with_weights`) instead of 3 separate ones -- cutting the
per-step kernel-weight computation from 4x down to 1x, and the gather call count from 3 down to 1.

Every piece of `fused_scatter_gather.py` is independently verified against DISCO-DJ's own
`scatter`/`gather` first (see that module and its own inline test); this driver's OWN regression
check (below) verifies the FULL pipeline still matches `run_no_split_production`'s output exactly.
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
from fused_scatter_gather import compute_cic_weights, scatter_with_weights, gather_multi_with_weights


@functools.lru_cache(maxsize=32)
def _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                       worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2,
                       chunk_size):
    assert worder == 2, "fused_scatter_gather is CIC-only (worder=2), matching this project's " \
                        "own 'CIC deposition only' non-negotiable."
    dtype = getattr(jnp, f"float{dtype_num}")
    shape = (res_pm,) * 3
    rhomean = n_part_tot / res_pm ** 3

    def full_loop(x, pi):
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=dtype_num, worder=worder,
                         chunk_size=chunk_size)
        phi = driver.fft_poisson_solve(delta0, boxsize).astype(dtype)
        phi_prev = phi
        A_mid_first = None
        for n in range(n_bullfrog_steps):
            x_mid = x + ddrift1s[n] * pi

            # Compute CIC weights ONCE per step, reused for the scatter below AND the fused gather.
            neighbor_coords, kernel = compute_cic_weights(x_mid, res_pm, boxsize, dtype_num=dtype_num)

            mesh0 = jnp.zeros(shape, dtype=dtype)
            raw_deposit = scatter_with_weights(mesh0, neighbor_coords, kernel, chunk_size=chunk_size)
            delta_actual = raw_deposit / rhomean - 1.0

            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])

            Ls = apply_laplacian(delta_actual, dx)
            phi_corrected = c0 * phi + c1 * delta_actual + c2 * Ls
            acc_grid = jnp.stack([-gradient(phi_corrected, dx, axis=ax) for ax in range(3)], axis=-1)
            A_mid = gather_multi_with_weights(acc_grid, neighbor_coords, kernel, chunk_size=chunk_size)

            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                       n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                       dtype_num=64, worder=2, check_momentum=True, apply_correction=True,
                       chunk_size=None):
    """`run_no_split_production` with the per-step scatter+3-gather force channel replaced by a
    fused compute-weights-once + scatter + 3-channel-gather pipeline (`fused_scatter_gather.py`).
    Same signature and same defaults; `apply_correction=False` still reproduces `driver.
    run_no_split`'s own output exactly (verified in __main__)."""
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
                                     c0, c1, c2, chunk_size)

    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    x, pi, A_mid_first = jitted_loop(x0, pi0)

    if check_momentum:
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_fused, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    import time
    from discodj import DiscoDJ
    from hyppm import forcesplit
    from run_no_split_production import run_no_split_production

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

    print("=== Regression check: apply_correction=False must match driver.run_no_split exactly ===")
    out_ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=TAU, check_momentum=False)
    out_dup = run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                 N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=False)
    rel = float(jnp.linalg.norm(out_dup["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-12, "run_no_split_fused does NOT match driver.run_no_split when correction is disabled!"
    print("  PASS.")

    print("\n=== Regression check: apply_correction=True must match run_no_split_production exactly ===")
    out_prod = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                       N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    out_fused = run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                   N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    rel2 = float(jnp.linalg.norm(out_fused["pos"] - out_prod["pos"]) / jnp.linalg.norm(out_prod["pos"]))
    print(f"  rel diff (should be ~0) = {rel2:.3e}")
    assert rel2 < 1e-12, "run_no_split_fused does NOT match run_no_split_production with correction on!"
    print("  PASS: the fused scatter/gather pipeline is an exact regression match.")

    print("\n=== Momentum conservation of the fused, corrected force ===")
    run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                       N_P, cs=CS, tau=TAU, check_momentum=True, apply_correction=True)
    print("  PASS (assert_momentum_conserved did not raise).")

    print("\n=== Speed check (single cold call, this tiny config -- compile-dominated, see the "
         "real benchmark script for the meaningful numbers) ===")
    t0 = time.time()
    run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                            N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    t_prod = time.time() - t0
    t0 = time.time()
    run_no_split_fused(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                       N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    t_fused = time.time() - t0
    print(f"  run_no_split_production: {t_prod:.3f}s")
    print(f"  run_no_split_fused:      {t_fused:.3f}s")
