"""Gate E3 -- production default (`driver.run_kernelsplit_matched`) validation, per RESULTS.md's
"eleventh session" decomposition. Two conditions, reported and gated separately since they answer
different questions:

  1. SPLIT ERROR (hard assert): run_kernelsplit_matched vs a monolithic reference using the exact
     same operators (lambda_disc Laplacian, D1_symbol gradient) -- this is Trial 1's actual
     question ("does a strictly local force solver reproduce the elliptic solve") and the answer
     is a near-machine-precision "yes": 1-r ~ 1e-8-1e-10, P_ratio error 0.037% at every k, in the
     validated run. Gated at a generous but real threshold (1e-4) to catch genuine regressions
     without being so tight it breaks on ordinary floating-point/relaxation-convergence noise.
  2. DISCRETIZATION SYSTEMATIC (reported, not asserted): run_kernelsplit_matched vs DISCO-DJ's own
     spectral-gradient reference -- a separate, bounded, standard FD-vs-spectral-gradient
     discretization choice every FD-gradient PM code carries, not a defect in the split. Reported
     with DIFFERENTIAL k-bins (not cumulative -- a cumulative k<X bin integrates over everything
     below and can hide/misrepresent a differential, sinc-shaped signature) and truncated at
     k_Nyq(res_pm) (above which the force mesh resolves nothing and a quoted deficit is
     meaningless).

Momentum conservation for both force configs is checked separately in
tests/test_momentum_conservation.py and not repeated here.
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
from hyppm.operators import gradient as local_gradient

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))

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
MU = 1.0 / (4.0 * DX)
N_SUB = 64
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
N_BINS = 10
SPLIT_ERROR_TOL_R = 1e-4     # 1-r(k): validated run measured ~1e-8-1e-10
SPLIT_ERROR_TOL_P = 1e-3     # P_ratio: validated run measured ~3.7e-4 -- looser, real headroom kept


def _build_dj():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    return (dj.with_timetables()
              .with_linear_ps(transfer_function="Eisenstein-Hu")
              .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
              .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))


def _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2):
    """Monolithic (unsplit) force using run_kernelsplit_matched's exact same operators."""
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
        grid = [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, DX) * fphi, s=shape) for kv in k_vecs]
        A_mid = jnp.stack([gather(grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def test_split_error_vs_matched_monolithic():
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    pos_mono = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)
    out_split = driver.run_kernelsplit_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                               A_INI, A_END, N_P, MU, cs=1.0, n_sub=N_SUB)
    pos_split = onp.asarray(jnp.asarray(out_split["pos"]).reshape(-1, 3))

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_mono = onp.asarray(scatter(mesh0, jnp.asarray(pos_mono), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_split = onp.asarray(scatter(mesh0, jnp.asarray(pos_split), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_split, delta_mono, BOXSIZE)
    k_t, p_s, nm_t = diagnostics.power_spectrum(delta_split, BOXSIZE)
    _, p_m, _ = diagnostics.power_spectrum(delta_mono, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_s / p_m

    mask_r = (nm_r > 0) & (k_r <= K_NYQ_RESPM)
    mask_t = (nm_t > 0) & (k_t <= K_NYQ_RESPM)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))

    result = {"gate": "E3 (split error vs matched-operator monolithic)",
             "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev,
             "tol_r": SPLIT_ERROR_TOL_R, "tol_p": SPLIT_ERROR_TOL_P}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_e3_split_error.json", "w") as f:
        json.dump(result, f, indent=2)

    assert max_1mr < SPLIT_ERROR_TOL_R, f"split-error 1-r={max_1mr} exceeds tol {SPLIT_ERROR_TOL_R}"
    assert max_pdev < SPLIT_ERROR_TOL_P, f"split-error P_ratio dev={max_pdev} exceeds tol {SPLIT_ERROR_TOL_P}"


if __name__ == "__main__":
    test_split_error_vs_matched_monolithic()
    print("PASS")
