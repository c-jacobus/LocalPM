"""Per the critique: the force-channel composite-ratio correction was tuned to minimize the WIDE
`k<=k_Nyq/2` band's own P_ratio (0.144->0.079, then ->0.049 after the taper fix), not the k<0.1
science band specifically -- the 2.5% number quoted there is whatever fell out, not a target.
Refit with the target restricted to k<=0.1 (taper above), using the now-properly-parametrized
blend (`kernelsplit.refit_composite_ratio`'s `k_lo_frac`/`k_hi_frac`, fractions of `k_Nyq/2` --
the same machinery, just retargeted), and compare against the existing k_lo=0.18/k_hi=0.35 default
at the fiducial config.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, hyperbolic, diagnostics, kernelsplit
from run_no_split_corrected import run_no_split_corrected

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
K_NYQ = onp.pi * RES_PM / BOXSIZE
K_NYQ_HALF = K_NYQ / 2.0
TAU = float(hyperbolic.critical_damping(CS, K_F))


def measure(c0, c1, c2, label, pos_fft, n_part_tot, cosmo, q, grad_phi_ini, grad_inv_mu2):
    out = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI,
                                 A_END, N_P, cs=CS, tau=TAU, c0=c0, c1=c1, c2=c2, c3=0.0,
                                 apply_correction=True, check_momentum=False)
    pos_corr = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_corr = onp.asarray(scatter(mesh0, jnp.asarray(pos_corr), n_part_tot, RES_PM, BOXSIZE,
                                     dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, jnp.asarray(pos_fft), n_part_tot, RES_PM, BOXSIZE,
                                    dtype_num=64, worder=2))
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_corr, delta_fft, BOXSIZE)
    k_t, p_corr, n_modes_t = diagnostics.power_spectrum(delta_corr, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_corr / p_fft
    results = {}
    for kt_label, kt in [("k<0.1", 0.1), ("k<=k_Nyq/2", K_NYQ_HALF)]:
        mr = (n_modes_r > 0) & (k_r <= kt)
        mt = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mr])) if onp.any(mr) else None
        max_pdev = float(onp.max(onp.abs(t_k[mt] - 1))) if onp.any(mt) else None
        results[kt_label] = dict(max_1mr=max_1mr, max_pdev=max_pdev)
        print(f"  [{label}] {kt_label}: max(1-r)={max_1mr:.5f}  max|P_ratio-1|={max_pdev:.5f}",
             flush=True)
    return results


def main():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables().with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]
    print(f"IC/LPT ready, {time.time() - t0:.1f}s", flush=True)

    print("=== DISCO-DJ spectral reference ===", flush=True)
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = onp.asarray(jnp.asarray(X_final).reshape(-1, 3))
    print(f"reference done, {time.time() - t0:.1f}s", flush=True)

    print(f"\n=== Existing default (k_lo=0.18, k_hi=0.35 absolute -> "
         f"frac=0.596831/1.160505) ===", flush=True)
    c0, c1, c2 = kernelsplit.refit_composite_ratio(RES_PM, BOXSIZE)
    print(f"  coeffs: c0={c0}, c1={c1:.6f}, c2={c2:.6f}", flush=True)
    measure(c0, c1, c2, "default(0.18/0.35)", pos_fft, n_part_tot, cosmo, q, grad_phi_ini,
           grad_inv_mu2)

    # Science-band-focused variants: taper starts AT/NEAR k<0.1 instead of 0.18.
    configs = [
        ("k_lo=0.08,k_hi=0.12", 0.08 / K_NYQ_HALF, 0.12 / K_NYQ_HALF),
        ("k_lo=0.10,k_hi=0.15", 0.10 / K_NYQ_HALF, 0.15 / K_NYQ_HALF),
        ("k_lo=0.10,k_hi=0.18", 0.10 / K_NYQ_HALF, 0.18 / K_NYQ_HALF),
    ]
    for label, k_lo_frac, k_hi_frac in configs:
        print(f"\n=== Science-band refit: {label} ===", flush=True)
        c0, c1, c2 = kernelsplit.refit_composite_ratio(RES_PM, BOXSIZE, k_lo_frac=k_lo_frac,
                                                       k_hi_frac=k_hi_frac)
        print(f"  coeffs: c0={c0}, c1={c1:.6f}, c2={c2:.6f}", flush=True)
        measure(c0, c1, c2, label, pos_fft, n_part_tot, cosmo, q, grad_phi_ini, grad_inv_mu2)

    print(f"\ntotal wall time: {time.time() - t0:.1f}s", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
