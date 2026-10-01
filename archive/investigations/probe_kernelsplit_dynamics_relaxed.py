"""Decisive end-to-end test: full BullFrog dynamics with the range-based kernel split --
long-range channel exact (spectral Gaussian filter, FFT -- accepted for now, cost optimization is
separate follow-up work), short-range channel via hyppm's own local damped-wave relaxation
(warm-started across BullFrog steps), sourced by the EXACT Gaussian-filtered high-pass density
(also FFT, for this decisive test -- gate_kernelsplit_production.py showed the cheap local
restrict/prolongate proxy for this filter is not yet accurate enough and is being treated as a
separate engineering problem, not a reason to doubt the architecture). No 2LPT force machinery
anywhere in the loop -- only used for generating the initial positions/momenta at a_ini, which is
standard practice independent of what force drives the subsequent evolution.

Compares against the DISCO-DJ FFT reference exactly as every other probe this session has.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather, deconvolve_mak
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import gradient_kernel

from hyppm import driver, forcesplit, hyperbolic, diagnostics
from kernelsplit import short_range_relaxation, hyperbolic_acceleration_local

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0

DX = BOXSIZE / RES_PM
import os
FACTOR = float(os.environ.get("FACTOR_OVERRIDE", 4))
RS = FACTOR * DX
CS = 1.0
SAFETY = 0.9
N_SUB = int(os.environ.get("N_SUB_OVERRIDE", 124))


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    k2 = sum(kv ** 2 for kv in k_vecs)
    gauss = jnp.exp(-k2 * RS ** 2)
    from discodj.core.kernels import inv_laplace_kernel
    G_hat = inv_laplace_kernel(k_vecs, order=0, with_jax=True)
    G_long_hat = G_hat * gauss

    tau = float(hyperbolic.critical_damping(CS, 1.0 / RS))
    deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
    print(f"dx={DX:.4f} rs={RS:.4f} n_sub={N_SUB} tau={tau:.5f} deta={deta:.4f}")

    phi_short = jnp.zeros(shape, dtype=dtype)
    phi_short_prev = jnp.zeros(shape, dtype=dtype)

    t0 = time.time()
    print("=== running kernel-split (relaxed short channel) BullFrog loop ===")
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

        fdelta = jnp.fft.rfftn(delta_actual)
        fphi_long = G_long_hat * fdelta
        delta_long = jnp.fft.irfftn(gauss * fdelta, s=shape)
        delta_short = delta_actual - delta_long

        long_grid = []
        for ax in range(3):
            grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
            long_grid.append(-jnp.fft.irfftn(grad_k * fphi_long, s=shape))
        A_long = jnp.stack([
            gather(long_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                  dtype_num=64, worder=2)
            for ax in range(3)
        ], axis=-1)

        phi_short, phi_short_prev = short_range_relaxation(phi_short, phi_short_prev, delta_short,
                                                            DX, deta, CS, tau, N_SUB)
        A_short = hyperbolic_acceleration_local(phi_short, x_mid, DX, BOXSIZE, RES_PM,
                                                dtype_num=64, worder=2)

        A_mid = A_long + A_short
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
        print(f"  step {n+1}/{N_P} done ({time.time()-t0:.1f}s elapsed)")

    pos_ours = x.reshape(-1, 3)
    print(f"our loop done ({time.time()-t0:.1f}s)")

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)
    delta_fft = scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2)

    for label, do_deconv in [("raw", False), ("deconvolved", True)]:
        d_ours, d_fft = delta_ours, delta_fft
        if do_deconv:
            d_ours = deconvolve_mak(d_ours, double_exponent=True, worder=2, with_jax=True)
            d_fft = deconvolve_mak(d_fft, double_exponent=True, worder=2, with_jax=True)
        d_ours, d_fft = onp.asarray(d_ours), onp.asarray(d_fft)

        k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(d_ours, d_fft, BOXSIZE)
        k_t, p_ours, n_modes_t = diagnostics.power_spectrum(d_ours, BOXSIZE)
        _, p_fft, _ = diagnostics.power_spectrum(d_fft, BOXSIZE)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_ours / p_fft

        print(f"--- kernel-split (relaxed short channel, n_sub={N_SUB}, {label}) vs DISCO-DJ FFT reference ---")
        for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
            mask_r = (n_modes_r > 0) & (k_r <= kt)
            mask_t = (n_modes_t > 0) & (k_t <= kt)
            max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
            max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
            # signed P ratio (mean, not max|.-1|) to see bias direction
            mean_signed = float(onp.mean(t_k[mask_t] - 1)) if onp.any(mask_t) else float("nan")
            print(f"  k<{kt}: max_1-r(k)={max_1mr:.5f}  max_|P_ratio-1|={max_pdev:.5f}  mean_signed_dev={mean_signed:+.5f}")


if __name__ == "__main__":
    main()
