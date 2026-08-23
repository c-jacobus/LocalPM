"""Idea #1's real test, ROUND 2 (refit): does the RESTRICTED-RANGE + high-k-taper composite-ratio
correction (per the user's own diagnosis of the 1-r regression / S4 surprise: the original fit
target, T_3D(k) itself, diverges from the MEASURED dynamical ratio above k~0.18, so a degree-2
polynomial calibrated against it keeps extrapolating that wrong trend out to k_Nyquist/2, injecting
spurious high-k force that decorrelates phases) resolve the 1-r regression while keeping the
P_ratio win? Same fiducial config/methodology as `e4_vs_spectral.py` (RES=256, RES_PM=192,
BOXSIZE=1000, N_p=6). Reports the k<0.1 science-band row explicitly (not just the k<=k_Nyquist/2
aggregate) and the FULL per-k profile, to show explicitly where the aggregate's own worst mode is
attained.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit, hyperbolic, diagnostics
from run_no_split_corrected import (run_no_split_corrected, C0, C1, C2, C3,
                                    C0_REFIT, C1_REFIT, C2_REFIT, C3_REFIT)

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
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def report(delta_a, delta_spectral, label, print_profile=False):
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_a, delta_spectral, BOXSIZE)
    k_t, p_a, n_modes_t = diagnostics.power_spectrum(delta_a, BOXSIZE)
    _, p_spectral, _ = diagnostics.power_spectrum(delta_spectral, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_spectral

    rows = {}
    for kt_label, kt in [("k<0.1", 0.1), ("k<=k_Nyq/2", K_NYQ_RESPM / 2)]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        k_at_max_pdev = float(k_t[mask_t][onp.argmax(onp.abs(t_k[mask_t] - 1))]) if onp.any(mask_t) else float("nan")
        print(f"[{label}] {kt_label}: max(1-r(k))={max_1mr:.4e}  max|P_ratio-1|={max_pdev:.4e} "
             f"(attained at k={k_at_max_pdev:.4f})")
        rows[kt_label] = {"max_1mr": max_1mr, "max_pdev": max_pdev, "k_at_max_pdev": k_at_max_pdev}

    if print_profile:
        print(f"  [{label}] full per-k profile (k<=k_Nyq/2={K_NYQ_RESPM/2:.3f}):")
        mask_t = (n_modes_t > 0) & (k_t <= K_NYQ_RESPM / 2)
        for kk, tt in zip(k_t[mask_t], t_k[mask_t]):
            print(f"    k={kk:.4f}  P_ratio-1={tt-1:+.4f}")
    return rows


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

    tau = float(hyperbolic.critical_damping(CS, K_F))

    print("--- (1) UNCORRECTED baseline (matches e4_vs_spectral.py) ---")
    out_base = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                      A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                      apply_correction=False)
    pos_base = jnp.asarray(out_base["pos"]).reshape(-1, 3)

    print(f"--- (2) OLD correction (lambda+S4, c0={C0} c1={C1} c2={C2} c3={C3}) ---")
    out_old = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                     A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                     apply_correction=True, c0=C0, c1=C1, c2=C2, c3=C3)
    pos_old = jnp.asarray(out_old["pos"]).reshape(-1, 3)

    print(f"--- (3) REFIT correction (restricted range + high-k taper, "
         f"c0={C0_REFIT} c1={C1_REFIT} c2={C2_REFIT} c3={C3_REFIT}) ---")
    out_refit = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                       A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                       apply_correction=True, c0=C0_REFIT, c1=C1_REFIT,
                                       c2=C2_REFIT, c3=C3_REFIT)
    pos_refit = jnp.asarray(out_refit["pos"]).reshape(-1, 3)

    print("--- (4) DISCO-DJ's own spectral-gradient reference ---")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_spectral = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_base = onp.asarray(scatter(mesh0, pos_base, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_old = onp.asarray(scatter(mesh0, pos_old, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_refit = onp.asarray(scatter(mesh0, pos_refit, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_spectral = onp.asarray(scatter(mesh0, pos_spectral, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    print("\n=== vs DISCO-DJ spectral reference (k<0.1 science band AND k<=k_Nyq/2 aggregate) ===")
    rows_base = report(delta_base, delta_spectral, "UNCORRECTED")
    rows_old = report(delta_old, delta_spectral, "OLD (lambda+S4)")
    rows_refit = report(delta_refit, delta_spectral, "REFIT (restricted+taper)", print_profile=True)

    result = {
        "config": {"res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE, "n_p": N_P},
        "uncorrected": rows_base, "old_lambda_s4": rows_old, "refit": rows_refit,
    }
    with open(RESULTS_DIR / "corrected_vs_spectral_refit.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'corrected_vs_spectral_refit.json'}")


if __name__ == "__main__":
    main()
