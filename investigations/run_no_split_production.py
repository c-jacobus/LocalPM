"""Combined "production" driver: everything from the composite-ratio-correction and jit-wrapping
investigations wired into ONE duplicate of `driver.run_no_split`, per the user's explicit
instruction after the ordered-plan checkpoint:
  - jax.jit wraps the whole per-BullFrog-step loop (`run_no_split_jitted.py`'s own mechanism --
    scatter/gather are custom_vjp/custom_jvp, not auto-jitted, and the loop calling them was a
    plain eager Python `for`; wrapping it is a pure dispatch-overhead removal, output unchanged
    to 2e-16 relative).
  - The force channel uses the REFIT composite-ratio correction (`run_no_split_corrected.py`'s
    mechanism, RESULTS.md "the 1-r regression and the S4 surprise, resolved"): `phi_corrected =
    c0*phi + c1*delta_res + c2*apply_laplacian(delta_res,dx)`, c0 pinned at 1.0, (c1,c2) from a
    least-squares fit of 1/T_3D(k) for k<=0.18 blended to 1.0 for k>=0.35. c3 (the S4 term) is
    fixed at 0 -- the refit's own recommended coefficients have c3=0 (the S4-inclusive variant
    tested WORSE in real dynamics despite winning the static linear-theory diagnostic, see
    CLAUDE.md's "eighteenth session" correction) -- so it's omitted here entirely rather than
    carried as a dead parameter.
  - The correction's (c0,c1,c2) are RESOLUTION-DEPENDENT (calibrated in terms of lambda_disc,
    which depends on dx=boxsize/res_pm) -- refit fresh via `composite_ratio_refit_general.
    refit_composite_ratio(res_pm, boxsize)` for whatever (res_pm, boxsize) this driver is actually
    called with, never reusing the RES_PM=192-specific numbers at a different resolution (the
    mesh-cost-tradeoff session already found the correction does NOT transfer usefully across
    resolutions on its own).
  - The CFL substep schedule is left at its default (`m_substep_multiplier` is not exposed at
    all): idea #6 (RESULTS.md, "Step 4 of the user's own ordered plan") found only a ~9% free
    margin before a sharp, one-step collapse to catastrophically wrong (not gracefully degraded)
    output -- not worth attacking for a 512^3 production run.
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


@functools.lru_cache(maxsize=32)
def _build_jitted_loop(res_pm, boxsize, n_part_tot, n_bullfrog_steps, dx, cs, tau, dtype_num,
                       worder, m_n, deta_n, alphas, betas, ddrift1s, ddrift2s, c0, c1, c2,
                       chunk_size):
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
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])
            A_mid = corrected_acceleration(phi, delta_actual, x_mid)
            if n == 0:
                A_mid_first = A_mid
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi, A_mid_first

    return jax.jit(full_loop)


def run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                            n_bullfrog_steps, cs=1.0, tau=None, k_split_hint=None, safety=0.9,
                            dtype_num=64, worder=2, check_momentum=True, apply_correction=True,
                            chunk_size=None):
    """Exact duplicate of `driver.run_no_split`'s own loop and math -- jit-wrapped, with the force
    channel replaced by the refit composite-ratio correction when `apply_correction=True`.
    `apply_correction=False` gives c0=1,c1=c2=0, an exact regression match to `driver.run_no_split`
    (and to `run_no_split_jitted.run_no_split_jitted`). `chunk_size` (None reproduces
    `driver.run_no_split`'s own unchunked behavior exactly) threads through to every
    `scatter`/`gather` call -- DISCO-DJ's own memory-reduction lever, needed at 512^3 scale where
    the unchunked calls OOM on a 40GB GPU (this changes HOW the particle-mesh ops are batched, not
    what they compute -- verified via the existing apply_correction=False regression check below,
    which passes at chunk_size=None; a chunked-vs-unchunked equality check is run explicitly in
    __main__ too)."""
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
        kernelsplit.assert_momentum_conserved(A_mid_first, label="run_no_split_production, step 0")

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


if __name__ == "__main__":
    import time
    from discodj import DiscoDJ
    from hyppm import forcesplit

    print("=== Regression check: apply_correction=False must match driver.run_no_split exactly ===")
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
    out_dup = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                      N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=False)
    rel = float(jnp.linalg.norm(out_dup["pos"] - out_ref["pos"]) / jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff (should be ~0) = {rel:.3e}")
    assert rel < 1e-13, "run_no_split_production does NOT match driver.run_no_split when correction is disabled!"
    print("  PASS: exact regression match with correction disabled.")

    print("\n=== Momentum conservation of the CORRECTED, jit-wrapped force ===")
    out_corr = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                       N_P, cs=CS, tau=TAU, check_momentum=True, apply_correction=True)
    print("  PASS (assert_momentum_conserved did not raise).")

    print("\n=== chunk_size threading: chunked must match unchunked exactly (needed at 512^3 scale) ===")
    n_part_tot = int(q.shape[0])
    out_chunked = run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                          N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True,
                                          chunk_size=n_part_tot // 4)
    rel_chunk = float(jnp.linalg.norm(out_chunked["pos"] - out_corr["pos"]) / jnp.linalg.norm(out_corr["pos"]))
    print(f"  rel diff, chunk_size=n/4 vs unchunked (should be ~0) = {rel_chunk:.3e}")
    assert rel_chunk < 1e-13, "chunk_size changes the computed result -- NOT just a memory-batching change!"
    print("  PASS: chunk_size is an exact no-op on the computed physics.")

    print("\n=== Speedup check (single cold call, this tiny config, vs driver.run_no_split) ===")
    t0 = time.time()
    driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                        N_P, cs=CS, tau=TAU, check_momentum=False)
    t_ref = time.time() - t0
    t0 = time.time()
    run_no_split_production(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                            N_P, cs=CS, tau=TAU, check_momentum=False, apply_correction=True)
    t_prod = time.time() - t0
    print(f"  driver.run_no_split:       {t_ref:.3f}s")
    print(f"  run_no_split_production:   {t_prod:.3f}s  (ratio {t_ref/t_prod:.2f}x; at this tiny "
         f"config a single cold call is compile-dominated either way -- see run_no_split_jitted.py's "
         f"own scenario A/B split for the real use-case-conditional numbers)")
