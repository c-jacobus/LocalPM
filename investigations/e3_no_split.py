"""First dynamical test of `driver.run_no_split` (RESULTS.md, "fourteenth session" -- the cs=c, no
force-split reset): same E3 methodology as `tests/test_e3_kernelsplit_matched.py` -- compare the
new run's final density field against a MONOLITHIC reference sharing the exact same discrete
operators (lambda_disc Laplacian, D1_symbol gradient -- these are `operators.apply_laplacian`'s and
`operators.gradient`'s own exact Fourier symbols, so this is an apples-to-apples "does the
hyperbolic time-stepper reproduce its own operators' elliptic solve" question, not confounded by
the FD-vs-spectral discretization systematic that shows up when comparing against DISCO-DJ's own
spectral-gradient reference).

tau = critical_damping(cs=1, k_split=k_F) = 2*c*k_F, per the proposed fix for the
source-interpolation transient (delta frozen across m_n substeps per BullFrog step) -- this run
uses the SIMPLER frozen-source baseline (no delta interpolation yet), specifically to measure
whether that transient is actually a problem before implementing the more complex fix.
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
N_BINS = 10


def _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2):
    """Monolithic (unsplit, elliptic-every-step) reference using the SAME operators as
    run_no_split's own force channel (lambda_disc Laplacian, D1_symbol gradient) -- copied from
    test_e3_kernelsplit_matched.py's own reference for an apples-to-apples comparison."""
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

    print(f"tau = critical_damping(cs=1, k_F={K_F:.5f}) = {TAU:.5f}")

    pos_mono = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    out_split = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                    A_INI, A_END, N_P, cs=CS, tau=TAU)
    pos_split = onp.asarray(jnp.asarray(out_split["pos"]).reshape(-1, 3))

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_mono = onp.asarray(scatter(mesh0, jnp.asarray(pos_mono), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_split = onp.asarray(scatter(mesh0, jnp.asarray(pos_split), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_split, delta_mono, BOXSIZE)
    k_t, p_s, nm_t = diagnostics.power_spectrum(delta_split, BOXSIZE)
    _, p_m, _ = diagnostics.power_spectrum(delta_mono, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_s / p_m

    rows = []
    print(f"{'k':>8} {'1-r(k)':>10} {'P_ratio-1':>10}")
    for i in range(len(k_r)):
        if nm_r[i] == 0 or k_r[i] > K_NYQ_RESPM:
            continue
        rows.append({"k": float(k_r[i]), "one_minus_r": float(1 - r_k[i]),
                    "p_ratio_dev": float(t_k[i] - 1) if nm_t[i] > 0 else None})
        print(f"{k_r[i]:8.4f} {1 - r_k[i]:10.6f} {t_k[i] - 1 if nm_t[i] > 0 else float('nan'):10.6f}")

    mask_r = (nm_r > 0) & (k_r <= K_NYQ_RESPM)
    mask_t = (nm_t > 0) & (k_t <= K_NYQ_RESPM)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))
    print(f"\nmax(1-r(k)) for k<=k_Nyq(res_pm): {max_1mr:.6f}")
    print(f"max|P_ratio-1| for k<=k_Nyq(res_pm): {max_pdev:.6f}")

    with open(RESULTS_DIR / "e3_no_split.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "cs": CS, "tau": TAU, "n_p": N_P},
                  "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
