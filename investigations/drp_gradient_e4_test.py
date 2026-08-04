"""DRP gradient E4 + momentum validation (RESULTS.md, "seventeenth session", task 4). Swaps
`run_no_split`'s force-extraction gradient (currently `operators.gradient`, 2nd-order central
difference, via `kernelsplit.short_range_acceleration`) for the DRP stencil
(`drp_gradient.gradient_drp`, m=6, fit to 0.8*k_Nyquist, RESULTS.md/`investigations/
drp_gradient.py`), WITHOUT touching any production file -- this is a standalone loop mirroring
`driver.run_no_split`'s structure exactly, with only the force-extraction step changed.

Three checks: (1) momentum conservation (should hold "for free" -- DRP is antisymmetric by
construction, same mechanism as the standard gradient); (2) Gate E4 style comparison against a
matched-operator monolithic reference that ALSO uses the DRP gradient (so this isolates "does the
split/architecture still work with this gradient," not conflated with the FD-vs-spectral gap);
(3) the actual target measurement -- against DISCO-DJ's spectral reference (same as
`investigations/e4_vs_spectral.py`), to see how much of the ~23% P_ratio gap the DRP gradient
closes.
"""
import json
import os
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

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE


def run_no_split_drp(cosmo, q, grad_phi_ini, grad_inv_mu2, check_momentum=True):
    """Mirrors driver.run_no_split exactly, except the force-extraction gradient is DRP, not the
    standard central difference."""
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

        acc_grid = [-drp.gradient_drp(phi, DX, ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        if n == 0 and check_momentum:
            kernelsplit.assert_momentum_conserved(A_mid, label="run_no_split_drp, step 0")

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def _run_monolithic_drp(cosmo, q, grad_phi_ini, grad_inv_mu2):
    """Matched-operator monolithic reference using the SAME DRP gradient (isolates split-error
    from the FD-vs-spectral gap, same logic as test_e3/e4's own matched references)."""
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = kernelsplit.lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)

    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        fdelta = jnp.fft.rfftn(delta_actual)
        fphi = G_hat_disc * fdelta
        grid = [-jnp.fft.irfftn(drp.drp_symbol(kv, DX) * fphi, s=shape) for kv in k_vecs]
        A_mid = jnp.stack([gather(grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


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

    out_drp = run_no_split_drp(cosmo, q, grad_phi_ini, grad_inv_mu2, check_momentum=True)
    print("momentum conservation: PASSED (no assertion raised)")
    pos_drp = jnp.asarray(out_drp["pos"]).reshape(-1, 3)

    pos_mono_drp = _run_monolithic_drp(cosmo, q, grad_phi_ini, grad_inv_mu2)
    max_1mr_split, max_pdev_split = compare(pos_drp, pos_mono_drp, n_part_tot, K_NYQ_RESPM)
    print(f"split-error check (DRP vs DRP-matched monolithic): 1-r={max_1mr_split:.3e}  Pdev={max_pdev_split:.3e}")

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_spectral = jnp.asarray(X_final).reshape(-1, 3)
    for kt in [0.3, 0.75, 1.0]:
        max_1mr, max_pdev = compare(pos_drp, pos_spectral, n_part_tot, kt)
        print(f"vs DISCO-DJ spectral, k<{kt}: max(1-r(k))={max_1mr:.4f}  max|P_ratio-1|={max_pdev:.4f}")

    with open(RESULTS_DIR / "drp_gradient_e4_test.json", "w") as f:
        json.dump({"split_error": {"max_1-r": max_1mr_split, "max_|Pratio-1|": max_pdev_split}},
                  f, indent=2)


if __name__ == "__main__":
    main()
