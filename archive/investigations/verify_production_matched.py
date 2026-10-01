"""Verify the PRODUCTION hyppm.driver.run_kernelsplit_matched reproduces the validated Fix 1
numbers against the DISCO-DJ FFT reference (computed first, per the established ordering fix).
"""
import gc
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
MU = 1.0 / (4.0 * (BOXSIZE / RES_PM))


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

    print("=== DISCO-DJ FFT reference (first) ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    gc.collect()

    print("=== production driver.run_kernelsplit_matched ===")
    out_ours = driver.run_kernelsplit_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                              A_INI, A_END, N_P, MU, cs=1.0, n_sub=64)
    pos_ours = onp.asarray(jnp.asarray(out_ours["pos"]).reshape(-1, 3))

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, jnp.asarray(pos_ours), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    print("--- production run_kernelsplit_matched vs DISCO-DJ FFT reference ---")
    for kt in [0.1, 0.3, 0.5, 0.603, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        print(f"  k<{kt}: max_1-r(k)={max_1mr:.5f}  max_|P_ratio-1|={max_pdev:.5f}")
    print("\nexpected: k<0.603: 1-r=0.00413 P_ratio=0.20747 | k<0.75: 1-r=0.00667 P_ratio=0.23421")


if __name__ == "__main__":
    main()
