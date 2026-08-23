"""Accuracy + momentum-conservation validation of the cascaded half-band restriction/prolongation
(`halfband_cascade.py`) against the SAME real 6-step BullFrog snapshot and methodology as
`validate_higher_order_mass_assignment.py` (idea #8's own accuracy table) -- so these numbers are
DIRECTLY comparable to the sinc/TSC/PCS rows already in RESULTS.md, not a fresh benchmark.

Two accuracy methodologies, both reported (per the decisive-test session's own finding that they
tell a consistent story once methodology is controlled for): (1) the ORIGINAL re-deposited-onto-
RES=256-analysis-mesh method (`validate_higher_order_mass_assignment.py`'s own convention, for
table comparability); (2) the cleaner force-FIELD-level (no CIC) method
(`decisive_force_path_test.py`'s convention), which isolates the force-computation path itself.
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
import halfband_cascade as hbc
import decisive_force_path_test as dfpt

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
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
HALF_WIDTHS_HB = [4, 6, 8]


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
    A_matched_grid = dfpt.long_range_force_matched_grid(delta_fine, BOXSIZE, DX_FINE, MU_1, dtype_num=64)

    # sinc regression baseline (should reproduce validate_higher_order_mass_assignment.py's own
    # sinc row -- sanity check before trusting the cascade rows)
    A_sinc = hma.long_range_force_telescoped_general(
        delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, pos, RES_PM, n_part_tot,
        kernel_family="sinc", half_width=24, dtype_num=64, worder=2)
    A_sinc_grid = dfpt.long_range_force_telescoped_grid(
        delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, RES_PM,
        kernel_family="sinc", half_width=24, dtype_num=64)

    aw = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    density = jnp.maximum(scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2) + 1.0, 1e-3)
    k_grid_analysis = onp.asarray(get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                                   relative=False, dtype_num=64, with_jax=False)["|k|"])
    k_grid_fine = onp.asarray(get_fourier_grid((RES_PM,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                               relative=False, dtype_num=64, with_jax=False)["|k|"])
    bin_edges = onp.linspace(2 * K_F, 0.75, N_BINS + 1)

    def redeposit_comparison(A_test, A_ref, label):
        total_resid = onp.zeros((RES, RES, RES // 2 + 1))
        total_ref = onp.zeros((RES, RES, RES // 2 + 1))
        total_test = onp.zeros((RES, RES, RES // 2 + 1))
        total_cross = onp.zeros((RES, RES, RES // 2 + 1), dtype=onp.complex128)
        for ax in range(3):
            ref_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                               weight=A_ref[:, ax:ax + 1]) / density
            test_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                                weight=A_test[:, ax:ax + 1]) / density
            f_ref = jnp.fft.rfftn(ref_grid)
            f_test = jnp.fft.rfftn(test_grid)
            total_resid += onp.asarray(jnp.abs(f_test - f_ref) ** 2)
            total_ref += onp.asarray(jnp.abs(f_ref) ** 2)
            total_test += onp.asarray(jnp.abs(f_test) ** 2)
            total_cross += onp.asarray(f_test * jnp.conj(f_ref))
        return _bin_and_print(total_resid, total_ref, total_test, total_cross, k_grid_analysis,
                              bin_edges, N_BINS, f"{label} [re-deposited, RES=256 analysis mesh]")

    def field_level_comparison(A_test_grids, A_ref_grids, label):
        total_resid = onp.zeros((RES_PM, RES_PM, RES_PM // 2 + 1))
        total_ref = onp.zeros((RES_PM, RES_PM, RES_PM // 2 + 1))
        total_test = onp.zeros((RES_PM, RES_PM, RES_PM // 2 + 1))
        total_cross = onp.zeros((RES_PM, RES_PM, RES_PM // 2 + 1), dtype=onp.complex128)
        for ax in range(3):
            f_ref = jnp.fft.rfftn(A_ref_grids[ax])
            f_test = jnp.fft.rfftn(A_test_grids[ax])
            total_resid += onp.asarray(jnp.abs(f_test - f_ref) ** 2)
            total_ref += onp.asarray(jnp.abs(f_ref) ** 2)
            total_test += onp.asarray(jnp.abs(f_test) ** 2)
            total_cross += onp.asarray(f_test * jnp.conj(f_ref))
        return _bin_and_print(total_resid, total_ref, total_test, total_cross, k_grid_fine,
                              bin_edges, N_BINS, f"{label} [force-field-level, no CIC, res_pm={RES_PM} mesh]")

    all_results = {"redeposited": {}, "field_level": {}}

    mom_sinc = kernelsplit.assert_momentum_conserved(A_sinc, tol=1e-8, label="cascade-regr-sinc")
    print(f"\nmomentum conservation (sinc regression): |mean|/RMS = {mom_sinc:.3e}")
    all_results["redeposited"]["sinc"] = redeposit_comparison(A_sinc, A_matched, "sinc(hw=24) regression")
    all_results["field_level"]["sinc"] = field_level_comparison(A_sinc_grid, A_matched_grid, "sinc(hw=24) regression")

    for hw in HALF_WIDTHS_HB:
        A_cascade = hbc.long_range_force_telescoped_cascade(
            delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, pos, RES_PM, n_part_tot,
            half_width_hb=hw, dtype_num=64, worder=2)
        A_cascade_grid = hbc.long_range_force_telescoped_cascade_grid(
            delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, RES_PM,
            half_width_hb=hw, dtype_num=64)

        mom = kernelsplit.assert_momentum_conserved(A_cascade, tol=1e-8, label=f"cascade-hw{hw}")
        print(f"\nmomentum conservation (cascade hw={hw}): |mean|/RMS = {mom:.3e}")

        all_results["redeposited"][f"cascade_hw{hw}"] = redeposit_comparison(
            A_cascade, A_matched, f"cascade(hw={hw})")
        all_results["field_level"][f"cascade_hw{hw}"] = field_level_comparison(
            A_cascade_grid, A_matched_grid, f"cascade(hw={hw})")
        all_results["redeposited"][f"cascade_hw{hw}_momentum"] = mom
        all_results["field_level"][f"cascade_hw{hw}_momentum"] = mom

    with open(RESULTS_DIR / "validate_halfband_cascade.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "factor_a": FACTOR_A, "factor_b": FACTOR_B,
                              "mu_1": MU_1, "mu_0": MU_0, "half_widths_hb": HALF_WIDTHS_HB,
                              "momentum_sinc": mom_sinc},
                  "results": all_results}, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'validate_halfband_cascade.json'}")


def _bin_and_print(total_resid, total_ref, total_test, total_cross, k_grid, bin_edges, n_bins, label):
    k_mean, resid_b, n_modes = diagnostics._bin_radially(total_resid, k_grid, bin_edges)
    _, ref_b, _ = diagnostics._bin_radially(total_ref, k_grid, bin_edges)
    _, cross_b, _ = diagnostics._bin_radially(onp.abs(total_cross), k_grid, bin_edges)
    _, test_b, _ = diagnostics._bin_radially(total_test, k_grid, bin_edges)

    rows = []
    print(f"\n=== {label} ===")
    print(f"{'k':>8} {'Nmod':>8} {'rel_err':>10} {'1-r(k)':>10} {'P_ratio-1':>10}")
    for i in range(n_bins):
        if n_modes[i] == 0:
            continue
        err = float(onp.sqrt(resid_b[i] / (ref_b[i] + 1e-300)))
        r_k = float(cross_b[i] / (onp.sqrt(ref_b[i] * test_b[i]) + 1e-300))
        p_ratio = float(onp.sqrt(test_b[i] / (ref_b[i] + 1e-300)))
        rows.append({"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "rel_err": err,
                    "one_minus_r": 1 - r_k, "p_ratio_dev": p_ratio - 1})
        print(f"{k_mean[i]:8.4f} {int(n_modes[i]):8d} {err:10.5f} {1 - r_k:10.5f} {p_ratio - 1:10.5f}")
    return rows


if __name__ == "__main__":
    main()
