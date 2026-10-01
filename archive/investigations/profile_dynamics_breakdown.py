"""Follow-up to profile_substep_memory.py: that script found the ISOLATED substep loop (pure
`hyperbolic.step` scanned 3055 times) runs in 1.235s at RES_PM=192 -- ~560 GB/s effective, a
respectable ~36% of A100 peak (1555 GB/s), NOT the ~55 GB/s / 11-28x-off-roofline the user's own
back-of-envelope estimate assumed (their estimate used a "measured dynamics time 9.5s" this script
could not independently source). This directly times the REAL run_no_split dynamics loop (6
BullFrog steps, each with its own scatter+field_subcycle+gather+kick) at the SAME RES_PM=192
config, separated from IC/setup time, to find out where the discrepancy actually comes from --
overhead outside the pure substep loop, or a different config than assumed.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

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


def main():
    print("--- building IC (not timed as 'dynamics') ---")
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini, grad_inv_mu2 = jnp.asarray(grad_phi_ini).reshape(-1, 3), jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    jax.block_until_ready(q)
    t_ic = time.time() - t0
    print(f"  IC build: {t_ic:.2f}s")

    tau = float(hyperbolic.critical_damping(CS, K_F))

    print("\n--- (a) full run_no_split, WARM (repeat after a cold call to exclude JIT compile) ---")
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                              N_P, cs=CS, tau=tau, check_momentum=False)
    jax.block_until_ready(out["pos"])  # cold call, compiles everything
    t0 = time.time()
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END,
                              N_P, cs=CS, tau=tau, check_momentum=False)
    jax.block_until_ready(out["pos"])
    t_full_warm = time.time() - t0
    print(f"  full run_no_split, warm (recompiled from scratch though -- new trace each call "
         f"since inputs are the same jnp arrays, JAX should reuse cache): {t_full_warm:.2f}s")

    print("\n--- (b) isolate: just the 6-BullFrog-step field_subcycle calls, same m_n schedule, "
         "excluding scatter/gather/IC (uses random phi/delta, not real physics -- pure substep-"
         "loop cost across 6 SEPARATE Python-level calls, matching run_no_split's own call "
         "pattern, not one big fused scan) ---")
    dx = BOXSIZE / RES_PM
    m_n, deta_n = driver.subcycle_counts(cosmo, driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)["all_a"],
                                         dx, CS, safety=0.9)
    print(f"  m_n = {m_n}")
    shape = (RES_PM,) * 3
    rng = onp.random.default_rng(0)
    phi = jnp.asarray(rng.normal(size=shape))
    phi_prev = jnp.asarray(rng.normal(size=shape))
    delta_res = jnp.asarray(rng.normal(size=shape))

    def six_step_loop(phi, phi_prev):
        for n in range(N_P):
            phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_res, dx, deta_n[n], CS, tau, m_n[n])
        return phi, phi_prev

    # warm-up (compile each of the 6 distinct m_n[n] variants once)
    out2 = six_step_loop(phi, phi_prev)
    jax.block_until_ready(out2)
    t0 = time.time()
    out2 = six_step_loop(phi, phi_prev)
    jax.block_until_ready(out2)
    t_substeps_only = time.time() - t0
    print(f"  6 separate field_subcycle calls (total {sum(m_n)} substeps), warm: {t_substeps_only:.3f}s")

    print("\n--- (c) isolate: scatter+gather cost alone, 6 BullFrog steps worth, real particle count ---")
    n_part_tot = q.shape[0]
    x = q  # dummy positions, real particle count
    phi_dummy = jnp.zeros(shape, dtype=jnp.float64)

    def six_step_scatter_gather(x):
        for n in range(N_P):
            mesh0 = jnp.zeros(shape, dtype=jnp.float64)
            delta_actual = scatter(mesh0, x, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
            acc_grid = [-jnp.gradient(phi_dummy, dx, axis=ax)[0] if False else phi_dummy for ax in range(3)]
            A_mid = jnp.stack([gather(phi_dummy, x, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                      dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        return delta_actual, A_mid

    out3 = six_step_scatter_gather(x)
    jax.block_until_ready(out3)
    t0 = time.time()
    out3 = six_step_scatter_gather(x)
    jax.block_until_ready(out3)
    t_scatter_gather = time.time() - t0
    print(f"  6x (1 scatter + 3 gathers), {n_part_tot} particles, warm: {t_scatter_gather:.3f}s")

    print(f"\n=== Summary ===")
    print(f"  full run_no_split (warm, includes everything): {t_full_warm:.2f}s")
    print(f"  substep loop alone (field_subcycle x6):         {t_substeps_only:.3f}s")
    print(f"  scatter+gather alone (x6):                      {t_scatter_gather:.3f}s")
    print(f"  sum of isolated pieces:                          {t_substeps_only+t_scatter_gather:.3f}s")
    print(f"  unaccounted (dispatch/other overhead):           "
         f"{t_full_warm-t_substeps_only-t_scatter_gather:.3f}s")


if __name__ == "__main__":
    main()
