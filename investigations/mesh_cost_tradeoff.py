"""Idea (user's own suggestion, following idea #1's success): if corrected-RES_PM=192 tracks
DISCO-DJ's spectral reference better in the science band than uncorrected-RES_PM=192 did, does
corrected-RES_PM=128 MATCH (or beat) uncorrected-RES_PM=192, at ~5x less field-solve work (fewer
substeps x fewer cells)? Direct A/B, not extrapolation -- CIC aliasing gets WORSE on a coarser
mesh, an effect the composite-ratio correction does nothing for, so this must be measured, not
assumed. Same fiducial IC/cosmology/N_p as every other comparison in this session; RES_PM=128's
own refit coefficients from `composite_ratio_refit_general.py`.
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
from run_no_split_corrected import run_no_split_corrected
from composite_ratio_refit_general import refit_composite_ratio

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")


def kresolved(delta_a, delta_spectral, boxsize, res, res_pm, label):
    k_nyq = onp.pi * res_pm / boxsize
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_a, delta_spectral, boxsize)
    k_t, p_a, n_modes_t = diagnostics.power_spectrum(delta_a, boxsize)
    _, p_spectral, _ = diagnostics.power_spectrum(delta_spectral, boxsize)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_spectral
    out = {}
    for kt_label, kt in [("k<0.1", 0.1), ("k<0.20 (common band)", 0.20)]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        print(f"[{label}] {kt_label} (k_Nyq={k_nyq:.3f}): max(1-r)={max_1mr:.4e}  max|P_ratio-1|={max_pdev:.4e}")
        out[kt_label] = {"max_1mr": max_1mr, "max_pdev": max_pdev}
    return out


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

    print("--- (1) UNCORRECTED, RES_PM=192 (current default) ---")
    out_192 = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, 192,
                                     A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                     apply_correction=False)
    pos_192 = jnp.asarray(out_192["pos"]).reshape(-1, 3)

    print("--- (2) CORRECTED, RES_PM=128 (refit coefficients for this resolution) ---")
    c128 = refit_composite_ratio(128, boxsize=BOXSIZE)
    out_128 = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, 128,
                                     A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                     apply_correction=True, c0=float(c128[0]), c1=float(c128[1]),
                                     c2=float(c128[2]), c3=0.0)
    pos_128 = jnp.asarray(out_128["pos"]).reshape(-1, 3)

    print("--- (3) UNCORRECTED, RES_PM=128 (for context: does the correction even help at 128?) ---")
    out_128_unc = run_no_split_corrected(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, 128,
                                        A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False,
                                        apply_correction=False)
    pos_128_unc = jnp.asarray(out_128_unc["pos"]).reshape(-1, 3)

    print("--- (4) DISCO-DJ's own spectral-gradient reference ---")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=192, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_spectral = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_192 = onp.asarray(scatter(mesh0, pos_192, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_128 = onp.asarray(scatter(mesh0, pos_128, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_128_unc = onp.asarray(scatter(mesh0, pos_128_unc, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_spectral = onp.asarray(scatter(mesh0, pos_spectral, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    print("\n=== vs DISCO-DJ spectral reference ===")
    r_192 = kresolved(delta_192, delta_spectral, BOXSIZE, RES, 192, "UNCORRECTED @ RES_PM=192 (baseline)")
    r_128u = kresolved(delta_128_unc, delta_spectral, BOXSIZE, RES, 128, "UNCORRECTED @ RES_PM=128")
    r_128 = kresolved(delta_128, delta_spectral, BOXSIZE, RES, 128, "CORRECTED @ RES_PM=128")

    print("\n=== Cost comparison (field-solve work, substeps x cells) ===")
    print("  RES_PM=192 -> 128: ~1.5x fewer substeps x ~3.4x fewer cells = ~5x less field-solve work")

    result = {"uncorrected_192": r_192, "uncorrected_128": r_128u, "corrected_128": r_128}
    with open(RESULTS_DIR / "mesh_cost_tradeoff.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'mesh_cost_tradeoff.json'}")


if __name__ == "__main__":
    main()
