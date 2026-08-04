"""First full BullFrog-dynamics test of `driver.run_kernelsplit_telescoped` (RESULTS.md,
"thirteenth session"): does the coarse-mesh/telescoping long channel -- validated so far only via
(a) static field-level accuracy and (b) momentum conservation on a single snapshot -- actually
produce a full simulation whose final density field agrees with the current, momentum-exact,
already-validated `run_kernelsplit_matched` production path? Same E3 methodology (split error vs a
matched-operator baseline, cross-correlation r(k) and power ratio, k-binned) but with
`run_kernelsplit_telescoped` in place of the monolithic reference used by the actual Gate E3.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics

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
MU_1 = 1.0 / (4.0 * DX)
MU_0 = MU_1 / 4.0
FACTOR_A = 4
FACTOR_B = 4
HALF_WIDTH = 24
N_SUB = 64
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
N_BINS = 10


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

    out_matched = driver.run_kernelsplit_matched(
        cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, MU_1,
        cs=1.0, n_sub=N_SUB)
    pos_matched = onp.asarray(jnp.asarray(out_matched["pos"]).reshape(-1, 3))

    out_telescoped = driver.run_kernelsplit_telescoped(
        cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, MU_1, MU_0,
        factor_a=FACTOR_A, factor_b=FACTOR_B, half_width=HALF_WIDTH, cs=1.0, n_sub=N_SUB)
    pos_telescoped = onp.asarray(jnp.asarray(out_telescoped["pos"]).reshape(-1, 3))

    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_matched = onp.asarray(scatter(mesh0, jnp.asarray(pos_matched), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_telescoped = onp.asarray(scatter(mesh0, jnp.asarray(pos_telescoped), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_telescoped, delta_matched, BOXSIZE)
    k_t, p_s, nm_t = diagnostics.power_spectrum(delta_telescoped, BOXSIZE)
    _, p_m, _ = diagnostics.power_spectrum(delta_matched, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_s / p_m

    rows = []
    print(f"{'k':>8} {'1-r(k)':>10} {'P_ratio-1':>10}")
    for i in range(len(k_r)):
        if nm_r[i] == 0 or k_r[i] > K_NYQ_RESPM:
            continue
        rows.append({"k": float(k_r[i]), "one_minus_r": float(1 - r_k[i]),
                    "p_ratio_dev": float(t_k[i] - 1) if nm_t[i] > 0 else None})
        print(f"{k_r[i]:8.4f} {1 - r_k[i]:10.5f} {t_k[i] - 1 if nm_t[i] > 0 else float('nan'):10.5f}")

    mask_r = (nm_r > 0) & (k_r <= K_NYQ_RESPM)
    mask_t = (nm_t > 0) & (k_t <= K_NYQ_RESPM)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))
    print(f"\nmax(1-r(k)) for k<=k_Nyq(res_pm): {max_1mr:.5f}")
    print(f"max|P_ratio-1| for k<=k_Nyq(res_pm): {max_pdev:.5f}")

    with open(RESULTS_DIR / "e3_telescoped_dynamics.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "mu_1": MU_1, "mu_0": MU_0, "factor_a": FACTOR_A,
                              "factor_b": FACTOR_B, "half_width": HALF_WIDTH, "n_p": N_P},
                  "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
