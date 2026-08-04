"""P2-C: full dynamical BullFrog comparison vs DISCO-DJ reference, using the lambda_disc-consistent
screened split (long channel via G_long_hat_disc, short channel via hyperbolic.step's screened
relaxation with LOCAL gradient extraction -- matching production/design constraints, accepting the
residual ~4.9% static completeness gap from the gradient-order mismatch quantified above). Compares
against the earlier Gaussian-continuum-split E2 baseline (0.0077 phase / 0.23 amplitude at k<0.75).
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import gradient_kernel

from hyppm import driver, forcesplit, hyperbolic, diagnostics
from hyppm.operators import gradient as local_gradient

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
MU = 1.0 / (4.0 * DX)
CS = 1.0
SAFETY = 0.9
N_SUB = 64


def lambda_disc(k_vecs, dx):
    return -(4.0 / dx ** 2) * sum(jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)
    S_disc = MU ** 2 / (MU ** 2 - lam)
    G_long_hat_disc = G_hat_disc * S_disc

    tau = float(hyperbolic.critical_damping(CS, MU))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    print(f"dx={DX:.4f} mu={MU:.5f} n_sub={N_SUB} tau={tau:.5f} deta={deta:.4f}")

    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    t0 = time.time()
    print("=== running lambda_disc-consistent screened kernel-split BullFrog loop ===")
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

        fdelta = jnp.fft.rfftn(delta_actual)
        fphi_long = G_long_hat_disc * fdelta
        long_grid = [-jnp.fft.irfftn(gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True) * fphi_long, s=shape)
                    for ax in range(3)]
        A_long = jnp.stack([gather(long_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                   dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        def body(carry, _):
            a, b = carry
            return hyperbolic.step(a, b, delta_actual, DX, deta, CS, tau, mu=MU), None
        (phi_short, phi_short_prev), _ = jax.lax.scan(body, (phi_short, phi_short_prev), None, length=N_SUB)

        short_grid = [-local_gradient(phi_short, DX, axis=ax) for ax in range(3)]
        A_short = jnp.stack([gather(short_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                    dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        A_mid = A_long + A_short
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    pos_ours = onp.asarray(x.reshape(-1, 3))
    print(f"our loop done ({time.time()-t0:.1f}s)")

    import gc
    del x, pi, phi_short, phi_short_prev, long_grid, short_grid, A_long, A_short, A_mid
    del fdelta, fphi_long, delta_actual, x_mid, pi1, x1
    gc.collect()
    jax.clear_caches()

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    print(f"--- lambda_disc-consistent screened split (n_sub={N_SUB}) vs DISCO-DJ FFT reference ---")
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        print(f"  k<{kt}: max_1-r(k)={max_1mr:.5f}  max_|P_ratio-1|={max_pdev:.5f}")
    print("\ncompare to Gaussian-continuum-split baseline: k<0.75: 1-r=0.00768 P_ratio=0.23285 | k<1.0: 1-r=0.00901 P_ratio=0.24217")


if __name__ == "__main__":
    main()
