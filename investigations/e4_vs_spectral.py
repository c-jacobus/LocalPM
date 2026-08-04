"""Task 1 (RESULTS.md, "seventeenth session"): the missing P(k)/r(k) number -- `run_no_split`
against DISCO-DJ's own SPECTRAL-gradient FFT reference (grad_kernel_order=4), not the
matched-operator monolithic reference Gate E4 uses (which shares hyppm's own 2nd-order local
gradient and so cannot see the FD-vs-spectral systematic at all). This is the number anyone
reading the write-up will ask for: is the ~23% FD-gradient discretization systematic already
measured for `run_kernelsplit_matched` (RESULTS.md, "eleventh session") also present, untouched,
in `run_no_split`, which uses the same local gradient (`kernelsplit.short_range_acceleration`'s
`operators.gradient`) for its only force channel?
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, hyperbolic, diagnostics

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))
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

CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
N_BINS = 15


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

    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                              A_INI, A_END, N_P, cs=CS, tau=TAU, check_momentum=False)
    pos_ours = jnp.asarray(out["pos"]).reshape(-1, 3)

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_spectral = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_spectral = onp.asarray(scatter(mesh0, pos_spectral, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_spectral, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_spectral, _ = diagnostics.power_spectrum(delta_spectral, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_spectral

    rows = []
    print(f"{'k':>8} {'1-r(k)':>10} {'P_ratio-1':>10}")
    for i in range(len(k_r)):
        if n_modes_r[i] == 0:
            continue
        one_minus_r = float(1 - r_k[i])
        p_dev = float(t_k[i] - 1) if n_modes_t[i] > 0 else None
        rows.append({"k": float(k_r[i]), "one_minus_r": one_minus_r, "p_ratio_dev": p_dev})
        print(f"{k_r[i]:8.4f} {one_minus_r:10.5f} {(p_dev if p_dev is not None else float('nan')):10.5f}")

    for kt in [0.3, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        print(f"\nk<{kt}: max(1-r(k))={max_1mr:.4f}  max|P_ratio-1|={max_pdev:.4f}")

    # force factor at 0.75*k_Nyquist(res_pm), the number the user quotes for the DRP gradient's
    # target improvement (0.30 -> ~0.97)
    k_075nyq = 0.75 * K_NYQ_RESPM
    idx = int(onp.argmin(onp.abs(k_t - k_075nyq)))
    print(f"\nforce factor (P_ratio) near 0.75*k_Nyq(res_pm)={k_075nyq:.4f} (k={k_t[idx]:.4f}): "
          f"{t_k[idx]:.4f}")

    with open(RESULTS_DIR / "e4_vs_spectral.json", "w") as f:
        json.dump({"config": {"res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE, "n_p": N_P},
                  "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
