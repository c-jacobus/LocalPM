"""Validate the new production `kernelsplit.long_range_force_telescoped` against the current
production `long_range_force_matched` (fine-mesh FFT long channel) on a real nbody snapshot: same
positions, same mu_1 (short/long boundary), same everything except the long channel's own
implementation. Checks (1) momentum conservation, (2) particle-level force agreement (k-binned,
mass-weighted deposit onto a common analysis mesh, same methodology as the original static
aliasing budget), before this is wired into `driver.py` as a selectable production path.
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

from hyppm import kernelsplit

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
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
HALF_WIDTH = 24
N_BINS = 10
K_F = 2 * onp.pi / BOXSIZE
K_CUT = onp.pi * (RES_PM / (FACTOR_A * FACTOR_B)) / BOXSIZE  # Band_B mesh's own Nyquist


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

    A_telescoped = kernelsplit.long_range_force_telescoped(
        delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, HALF_WIDTH,
        pos, RES_PM, n_part_tot, dtype_num=64, worder=2)

    mom_ratio = kernelsplit.assert_momentum_conserved(A_telescoped, tol=1e-10, label="telescoped")
    print(f"momentum conservation (telescoped): |mean|/RMS = {mom_ratio:.3e}")

    rel_rms = float(jnp.linalg.norm(A_telescoped - A_matched) / (jnp.linalg.norm(A_matched) + 1e-300))
    print(f"overall relative RMS difference (telescoped vs matched): {rel_rms:.5f}")

    aw = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    density = jnp.maximum(scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2) + 1.0, 1e-3)
    total_resid = onp.zeros((RES, RES, RES // 2 + 1))
    total_ref = onp.zeros((RES, RES, RES // 2 + 1))
    total_power_telescoped = onp.zeros((RES, RES, RES // 2 + 1))
    total_cross = onp.zeros((RES, RES, RES // 2 + 1), dtype=onp.complex128)
    for ax in range(3):
        matched_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                               weight=A_matched[:, ax:ax + 1]) / density
        telescoped_grid = scatter(aw, pos, n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2,
                                  weight=A_telescoped[:, ax:ax + 1]) / density
        f_matched = jnp.fft.rfftn(matched_grid)
        f_telescoped = jnp.fft.rfftn(telescoped_grid)
        total_resid += onp.asarray(jnp.abs(f_telescoped - f_matched) ** 2)
        total_ref += onp.asarray(jnp.abs(f_matched) ** 2)
        total_power_telescoped += onp.asarray(jnp.abs(f_telescoped) ** 2)
        total_cross += onp.asarray(f_telescoped * jnp.conj(f_matched))

    k_grid = onp.asarray(get_fourier_grid((RES,) * 3, boxsize=BOXSIZE, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])
    bin_edges = onp.linspace(2 * K_F, 0.75, N_BINS + 1)

    from hyppm import diagnostics
    k_mean, resid_b, n_modes = diagnostics._bin_radially(total_resid, k_grid, bin_edges)
    _, ref_b, _ = diagnostics._bin_radially(total_ref, k_grid, bin_edges)
    _, cross_b, _ = diagnostics._bin_radially(onp.abs(total_cross), k_grid, bin_edges)
    _, power_telescoped_b, _ = diagnostics._bin_radially(total_power_telescoped, k_grid, bin_edges)

    rows = []
    print(f"\n{'k':>8} {'Nmod':>8} {'rel_err':>10} {'1-r(k)':>10}")
    for i in range(N_BINS):
        if n_modes[i] == 0:
            continue
        err = float(onp.sqrt(resid_b[i] / (ref_b[i] + 1e-300)))
        r_k = float(cross_b[i] / (onp.sqrt(ref_b[i] * power_telescoped_b[i]) + 1e-300))
        rows.append({"k": float(k_mean[i]), "n_modes": int(n_modes[i]), "rel_err": err, "one_minus_r": 1 - r_k})
        print(f"{k_mean[i]:8.4f} {int(n_modes[i]):8d} {err:10.5f} {1 - r_k:10.5f}")

    with open(RESULTS_DIR / "validate_telescoped_production.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "factor_a": FACTOR_A, "factor_b": FACTOR_B,
                              "half_width": HALF_WIDTH, "mu_1": MU_1, "mu_0": MU_0},
                  "momentum_ratio": mom_ratio, "overall_rel_rms": rel_rms, "rows": rows}, f, indent=2)


if __name__ == "__main__":
    main()
