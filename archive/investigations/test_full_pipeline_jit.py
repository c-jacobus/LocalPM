"""Does the 189.6x scatter/gather JIT-wrapping win (test_jit_wrapping.py) hold for the FULL
`run_no_split`-equivalent pipeline (scatter + field_subcycle + short_range_acceleration + kick, 6
BullFrog steps), not just an isolated scatter/gather microbenchmark? `driver.run_no_split` itself
is a plain Python `for` loop -- NOT wrapped in an outer `jax.jit` -- calling `scatter`/`gather`
(custom_vjp/custom_jvp-decorated, NOT auto-jitted) and `field_subcycle` (internally
`jax.lax.scan`-based, but the OUTER per-BullFrog-step Python loop calling it 6 times is not itself
jitted) eagerly, once per step. Tests the SAME per-step body, with vs without an enclosing
`jax.jit`, using only concrete (non-traced) schedule values closed over -- exactly matching how
`run_no_split` already structures its own per-step Python floats/ints.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic, kernelsplit

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
DX = BOXSIZE / RES_PM


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini, grad_inv_mu2 = jnp.asarray(grad_phi_ini).reshape(-1, 3), jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]
    tau = float(hyperbolic.critical_damping(CS, K_F))

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], DX, CS, safety=0.9)
    deta_n = [float(d) for d in deta_n]
    alphas = [float(a) for a in schedule["alpha"]]
    betas = [float(b) for b in schedule["beta"]]
    ddrift1s = [float(d) for d in schedule["ddrift1"]]
    ddrift2s = [float(d) for d in schedule["ddrift2"]]

    shape = (RES_PM,) * 3
    x0, pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)

    def full_pipeline(x, pi):
        mesh0 = jnp.zeros(shape, dtype=jnp.float64)
        delta0 = scatter(mesh0, x, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        phi = driver.fft_poisson_solve(delta0, BOXSIZE)
        phi_prev = phi
        for n in range(N_P):
            x_mid = x + ddrift1s[n] * pi
            mesh0 = jnp.zeros(shape, dtype=jnp.float64)
            delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, DX, deta_n[n], CS, tau, m_n[n])
            A_mid = kernelsplit.short_range_acceleration(phi, x_mid, DX, BOXSIZE, RES_PM, dtype_num=64, worder=2)
            pi1 = alphas[n] * pi + betas[n] * A_mid
            x1 = x_mid + ddrift2s[n] * pi1
            x, pi = x1, pi1
        return x, pi

    print("=== (a) EAGER (matches driver.run_no_split's own actual dispatch pattern) ===")
    out = full_pipeline(x0, pi0)
    jax.block_until_ready(out)
    t0 = time.time()
    out_eager = full_pipeline(x0, pi0)
    jax.block_until_ready(out_eager)
    t_eager = time.time() - t0
    print(f"  6-step full pipeline, EAGER: {t_eager:.3f}s")

    print("\n=== (b) JIT-wrapped (same computation, one enclosing jax.jit) ===")
    f_jit = jax.jit(full_pipeline)
    out = f_jit(x0, pi0)
    jax.block_until_ready(out)
    t0 = time.time()
    out_jit = f_jit(x0, pi0)
    jax.block_until_ready(out_jit)
    t_jit = time.time() - t0
    print(f"  6-step full pipeline, JIT-wrapped: {t_jit:.3f}s  (speedup {t_eager/t_jit:.1f}x)")

    rel = float(jnp.linalg.norm(out_jit[0] - out_eager[0]) / jnp.linalg.norm(out_eager[0]))
    print(f"\n  correctness check: rel diff between eager and jit-wrapped outputs = {rel:.3e}")

    print(f"\n=== Also compare against driver.run_no_split itself, unmodified, for a sanity cross-check ===")
    out_ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=tau, check_momentum=False)
    jax.block_until_ready(out_ref["pos"])
    t0 = time.time()
    out_ref = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                                  N_P, cs=CS, tau=tau, check_momentum=False)
    jax.block_until_ready(out_ref["pos"])
    t_ref = time.time() - t0
    print(f"  driver.run_no_split (unmodified), warm: {t_ref:.3f}s")
    rel2 = float(jnp.linalg.norm(out_jit[0].reshape(-1,3) - out_ref["pos"].reshape(-1,3)) /
                jnp.linalg.norm(out_ref["pos"]))
    print(f"  rel diff vs jit-wrapped duplicate: {rel2:.3e}")


if __name__ == "__main__":
    main()
