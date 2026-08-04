"""DRP stencil width scan (RESULTS.md, "seventeenth session" follow-up): the m=6 DRP gradient
(fit to 0.8*k_Nyq, symbol/k=0.973 there) gave a SURPRISING, unexpected result -- P_ratio dev vs
DISCO-DJ's spectral reference got dramatically WORSE (1.91 at k<0.75) than the standard 2nd-order
central-difference gradient's own 0.234, not better as hoped. The stencil's own transfer function
and real-space/Fourier-space self-consistency were both verified clean. This scans m in {1
(=central difference, sanity check), 3, 4, 6} to see whether the degradation scales with stencil
width (supporting a "wider, more spectral-like stencil rings on the real, sharply nonlinear z=0
density field" hypothesis) or is present even at narrow widths (suggesting a different problem).
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, diagnostics, kernelsplit

import drp_gradient as drp

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
M_LIST = [1, 3, 4, 6]


def run_no_split_with_gradient(cosmo, q, grad_phi_ini, grad_inv_mu2, coeffs):
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], DX, CS, safety=0.9)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (RES_PM,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, BOXSIZE).astype(dtype)
    phi_prev = phi

    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, DX, deta_n[n], CS, TAU, m_n[n])
        acc_grid = [-drp.gradient_drp(phi, DX, ax, coeffs=coeffs) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return x.reshape(-1, 3)


def compare(pos_a, pos_b, n_part_tot, k_cut):
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_a = onp.asarray(scatter(mesh0, jnp.asarray(pos_a), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_b = onp.asarray(scatter(mesh0, jnp.asarray(pos_b), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_a, delta_b, BOXSIZE)
    k_t, p_a, nm_t = diagnostics.power_spectrum(delta_a, BOXSIZE)
    _, p_b, _ = diagnostics.power_spectrum(delta_b, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_b
    mask_r = (nm_r > 0) & (k_r <= k_cut)
    mask_t = (nm_t > 0) & (k_t <= k_cut)
    max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
    return max_1mr, max_pdev


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_spectral = jnp.asarray(X_final).reshape(-1, 3)

    results = {}
    for m in M_LIST:
        coeffs = onp.array([0.5]) if m == 1 else drp.fit_drp_coeffs(m)
        pos = run_no_split_with_gradient(cosmo, q, grad_phi_ini, grad_inv_mu2, coeffs)
        row = {}
        for kt in [0.3, 0.75, 1.0]:
            max_1mr, max_pdev = compare(pos, pos_spectral, n_part_tot, kt)
            row[f"k<{kt}"] = {"max_1-r": max_1mr, "max_|Pratio-1|": max_pdev}
            print(f"m={m} k<{kt}: 1-r={max_1mr:.4f}  Pdev={max_pdev:.4f}")
        results[str(m)] = row

    with open(RESULTS_DIR / "drp_m_scan.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
