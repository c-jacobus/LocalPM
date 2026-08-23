"""Momentum conservation + static field-level, k-resolved accuracy of
`higher_order_mass_assignment.long_range_force_telescoped_general` for kernel_family in
{"sinc" (regression check), "tsc", "pcs"}, against the current production
`kernelsplit.long_range_force_matched` (fine-mesh FFT) -- same methodology and same fiducial
config as `validate_telescoped_production.py` ("thirteenth session"), so the sinc-family numbers
here should reproduce that session's own numbers as a sanity check before trusting TSC/PCS.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from discodj.core.grids import get_fourier_grid

from hyppm import kernelsplit, diagnostics
import higher_order_mass_assignment as hma

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX_FINE = BOXSIZE / RES_PM
MU_1 = 1.0 / (4.0 * DX_FINE)
MU_0 = MU_1 / 4.0
FACTOR_A = 4
FACTOR_B = 4
HALF_WIDTH = 24  # sinc only
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)

    mesh_fine = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_fine = scatter(mesh_fine, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

    A_matched = kernelsplit.long_range_force_matched(
        delta_fine, BOXSIZE, DX_FINE, MU_1, pos, RES_PM, n_part_tot, dtype_num=64, worder=2)

    aw = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    density = jnp.maximum(scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2) + 1.0, 1e-3)
    k_grid = onp.asarray(get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])
    bin_edges = onp.linspace(2 * K_F, 0.75, N_BINS + 1)

    all_results = {}
    for family in ["sinc", "tsc", "pcs"]:
        A_tel = hma.long_range_force_telescoped_general(
            delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, pos, RES_PM, n_part_tot,
            kernel_family=family, half_width=HALF_WIDTH, dtype_num=64, worder=2)

        mom_ratio = kernelsplit.assert_momentum_conserved(A_tel, tol=1e-8, label=f"telescoped-{family}")
        print(f"\n=== kernel_family={family} ===")
        print(f"momentum conservation: |mean|/RMS = {mom_ratio:.3e}")

        rel_rms = float(jnp.linalg.norm(A_tel - A_matched) / (jnp.linalg.norm(A_matched) + 1e-300))
        print(f"overall relative RMS difference (telescoped vs matched): {rel_rms:.5f}")

        total_resid = onp.zeros((RES, RES, RES // 2 + 1))
        total_ref = onp.zeros((RES, RES, RES // 2 + 1))
        total_power_tel = onp.zeros((RES, RES, RES // 2 + 1))
        total_cross = onp.zeros((RES, RES, RES // 2 + 1), dtype=onp.complex128)
        for ax in range(3):
            matched_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                                   weight=A_matched[:, ax:ax + 1]) / density
            tel_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                               weight=A_tel[:, ax:ax + 1]) / density
            f_matched = jnp.fft.rfftn(matched_grid)
            f_tel = jnp.fft.rfftn(tel_grid)
            total_resid += onp.asarray(jnp.abs(f_tel - f_matched) ** 2)
            total_ref += onp.asarray(jnp.abs(f_matched) ** 2)
            total_power_tel += onp.asarray(jnp.abs(f_tel) ** 2)
            total_cross += onp.asarray(f_tel * jnp.conj(f_matched))

        k_mean, resid_b, n_modes = diagnostics._bin_radially(total_resid, k_grid, bin_edges)
        _, ref_b, _ = diagnostics._bin_radially(total_ref, k_grid, bin_edges)
        _, cross_b, _ = diagnostics._bin_radially(onp.abs(total_cross), k_grid, bin_edges)
        _, power_tel_b, _ = diagnostics._bin_radially(total_power_tel, k_grid, bin_edges)

        rows = []
        print(f"{'k':>8} {'Nmod':>8} {'rel_err':>10} {'1-r(k)':>10} {'P_ratio-1':>10}")
        for i in range(N_BINS):
            if n_modes[i] == 0:
                continue
            err = float(onp.sqrt(resid_b[i] / (ref_b[i] + 1e-300)))
            r_k = float(cross_b[i] / (onp.sqrt(ref_b[i] * power_tel_b[i]) + 1e-300))
            p_ratio = float(onp.sqrt(power_tel_b[i] / (ref_b[i] + 1e-300)))
            rows.append({"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "rel_err": err,
                        "one_minus_r": 1 - r_k, "p_ratio_dev": p_ratio - 1})
            print(f"{k_mean[i]:8.4f} {int(n_modes[i]):8d} {err:10.5f} {1 - r_k:10.5f} {p_ratio - 1:10.5f}")

        all_results[family] = {"momentum_ratio": mom_ratio, "overall_rel_rms": rel_rms, "rows": rows}

    with open(RESULTS_DIR / "validate_higher_order_mass_assignment.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "factor_a": FACTOR_A, "factor_b": FACTOR_B,
                              "half_width": HALF_WIDTH, "mu_1": MU_1, "mu_0": MU_0},
                  "results": all_results}, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'validate_higher_order_mass_assignment.json'}")


if __name__ == "__main__":
    main()
