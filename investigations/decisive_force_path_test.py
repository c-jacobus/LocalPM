"""Follow-up to idea #8 (RESULTS.md "Idea #8", CLAUDE.md same section) after a domain-expert
critique (three parts, preserved in the task/RESULTS write-up): (1) 1-r(k) is a clean aliasing-
only measurement (the window part of a mass-assignment kernel cancels exactly in a cross-
correlation coefficient); (2) the reported "deep in the science band" k=0.0645 is simultaneously
ALREADY PAST Band_B's own Nyquist (k/k_Nyq(Band_B)=1.71 at this session's actual config -- see the
arithmetic block below, recomputed directly from this script's own constants, not assumed) --
aliasing is expected there, not a numerical anomaly; (3) PCS's even-length kernel could introduce
a coherent centering/phase shift that would ALSO reduce r(k) and be mistaken for aliasing -- cheap
discriminator: arg(cross-spectrum) vs k should show a straight-line ramp for a genuine offset, and
phase noise (no ramp) for genuine aliasing.

THE DECISIVE TEST: compute the long-range FORCE FIELD (not a re-gathered/re-scattered particle or
analysis-mesh quantity -- bypasses the CIC gather-to-particle step AND the CIC re-scatter-for-
analysis step used by `validate_higher_order_mass_assignment.py`, isolating the force-computation
path itself) on the SAME fine (res_pm=192) analysis-free mesh, three ways:
  (a) exact fine-mesh FFT (`kernelsplit.long_range_force_matched`'s own grid, pre-gather)
  (b) sinc-restricted telescoped (`higher_order_mass_assignment.long_range_force_telescoped_general`,
      pre-gather, kernel_family="sinc" -- the existing "regression" row)
  (c) TSC-deposited telescoped (same, kernel_family="tsc")
  (d) PCS-deposited telescoped (same, kernel_family="pcs")
Cross-correlate (a) vs (b)/(c)/(d) directly on this mesh: k-resolved r(k), P_ratio(k), AND
arg(cross-spectrum) vs k along a single Cartesian axis line (not shell-averaged -- shell-averaging
a coherent, axis-symmetric offset's phase can partially self-cancel across a shell's many
directions, per the expert's own point 1 caveat about anisotropic windows).

Duplicates (never edits) `hyppm/kernelsplit.py` and `higher_order_mass_assignment.py` internals,
stopping one step short of `gather`/`gather_fine` -- everything else (density snapshot generation,
kernel definitions, band Green's function) is reused verbatim via import, not re-derived.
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
K_NYQ_FINE = onp.pi * RES_PM / BOXSIZE
RES_A = RES_PM // FACTOR_A
RES_B = RES_A // FACTOR_B
K_NYQ_A = onp.pi * RES_A / BOXSIZE
K_NYQ_B = onp.pi * RES_B / BOXSIZE


def print_nyquist_arithmetic():
    print("=== recomputed Nyquist arithmetic (this script's own constants, not assumed) ===")
    print(f"RES_PM={RES_PM}  dx_fine={DX_FINE:.4f}  MU_1={MU_1:.4f}  MU_0={MU_0:.4f}")
    print(f"Band_A: res_a={RES_A}  k_Nyq_A={K_NYQ_A:.4f}")
    print(f"Band_B: res_b={RES_B}  k_Nyq_B={K_NYQ_B:.4f}")
    print(f"Fine mesh Nyquist: k_Nyq_fine={K_NYQ_FINE:.4f}")
    for k in [0.0645, 0.1301, 0.2013, 0.3471, 0.7144]:
        print(f"  k={k:.4f}: k/k_Nyq_A={k/K_NYQ_A:.3f}  k/k_Nyq_B={k/K_NYQ_B:.3f}  "
             f"k/k_Nyq_fine={k/K_NYQ_FINE:.3f}")
    print()


# ---------------------------------------------------------------------------
# Grid-level (ungathered) duplicates -- stop one step short of `gather`/`gather_fine` so the force
# FIELD itself can be cross-correlated on the fine mesh directly, with no CIC step anywhere in this
# comparison (isolates the force-computation path per the task's own instruction).
# ---------------------------------------------------------------------------

def long_range_force_matched_grid(delta, boxsize, dx, mu, dtype_num=64):
    """Duplicate of `kernelsplit.long_range_force_matched`, returning the 3 real-space force
    grids directly (no `gather` to particle positions)."""
    G_long_hat, _ = kernelsplit.screened_split_kernels(delta.shape, boxsize, dx, mu, dtype_num=dtype_num)
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = G_long_hat * jnp.fft.rfftn(delta)
    return [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]


def long_range_force_telescoped_grid(delta_fine, boxsize, mu_1, mu_0, factor_a, factor_b,
                                     res_pm, kernel_family="sinc", half_width=24, dtype_num=64):
    """Duplicate of `higher_order_mass_assignment.long_range_force_telescoped_general`, returning
    grids_a_fine + grids_b_fine directly (no `gather_fine`). Same physics, same restriction/
    prolongation calls, just stopped one step earlier."""
    res_a = res_pm // factor_a
    res_b = res_a // factor_b
    dx_a = boxsize / res_a
    dx_b = boxsize / res_b
    shape_fine = (res_pm,) * delta_fine.ndim
    shape_a = (res_a,) * delta_fine.ndim
    ndim = delta_fine.ndim

    kernel, offsets = hma.get_kernel_offsets(kernel_family, factor_a, half_width)
    kernel_b, offsets_b = hma.get_kernel_offsets(kernel_family, factor_b, half_width)

    delta_a = hma.local_restrict_general(delta_fine, kernel, offsets, factor_a)
    delta_b = hma.local_restrict_general(delta_a, kernel_b, offsets_b, factor_b)

    G_a = hma.band_kernel_hat(delta_a.shape, boxsize, dx_a, mu_1, mu_0, dtype_num=dtype_num)
    G_b = hma.band_kernel_hat(delta_b.shape, boxsize, dx_b, mu_0, None, dtype_num=dtype_num)

    def force_grids(delta, G_hat, dx):
        k_vecs = get_fourier_grid(delta.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                                  relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
        fphi = G_hat * jnp.fft.rfftn(delta)
        return [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=delta.shape) for kv in k_vecs]

    grids_a = force_grids(delta_a, G_a, dx_a)
    grids_a_fine = [hma.prolongate_general(g, kernel, offsets, factor_a, shape_fine) * factor_a ** ndim
                    for g in grids_a]

    grids_b = force_grids(delta_b, G_b, dx_b)
    grids_b_a = [hma.prolongate_general(g, kernel_b, offsets_b, factor_b, shape_a) * factor_b ** ndim
                for g in grids_b]
    grids_b_fine = [hma.prolongate_general(g, kernel, offsets, factor_a, shape_fine) * factor_a ** ndim
                    for g in grids_b_a]

    return [grids_a_fine[i] + grids_b_fine[i] for i in range(ndim)]


def k_resolved_comparison(A_test_grids, A_ref_grids, boxsize, res, n_bins, bin_edges, label):
    """Isotropic (shell-averaged, all 3 axes combined) 1-r(k)/P_ratio(k), same combination
    convention as `validate_higher_order_mass_assignment.py`'s own re-deposited version, but
    applied DIRECTLY to the force grids (no CIC anywhere)."""
    k_grid = onp.asarray(get_fourier_grid((res,) * 3, boxsize=boxsize, sparse_k_vecs=False, full=False,
                                          relative=False, dtype_num=64, with_jax=False)["|k|"])
    total_resid = onp.zeros((res, res, res // 2 + 1))
    total_ref = onp.zeros((res, res, res // 2 + 1))
    total_test = onp.zeros((res, res, res // 2 + 1))
    total_cross = onp.zeros((res, res, res // 2 + 1), dtype=onp.complex128)
    for ax in range(3):
        f_ref = jnp.fft.rfftn(A_ref_grids[ax])
        f_test = jnp.fft.rfftn(A_test_grids[ax])
        total_resid += onp.asarray(jnp.abs(f_test - f_ref) ** 2)
        total_ref += onp.asarray(jnp.abs(f_ref) ** 2)
        total_test += onp.asarray(jnp.abs(f_test) ** 2)
        total_cross += onp.asarray(f_test * jnp.conj(f_ref))

    k_mean, resid_b, n_modes = diagnostics._bin_radially(total_resid, k_grid, bin_edges)
    _, ref_b, _ = diagnostics._bin_radially(total_ref, k_grid, bin_edges)
    _, cross_b, _ = diagnostics._bin_radially(onp.abs(total_cross), k_grid, bin_edges)
    _, test_b, _ = diagnostics._bin_radially(total_test, k_grid, bin_edges)

    rows = []
    print(f"\n=== {label}: force-FIELD-level (no CIC) k-resolved comparison, fine mesh res={res} ===")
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


def phase_ramp_check(A_test_grids, A_ref_grids, boxsize, res, axis_force=0, axis_k="x"):
    """arg(cross-spectrum) vs k along a single Cartesian k-axis line (ky=kz=0 for axis_k="x"),
    for ONE force component (axis_force) -- per the expert's point 3, a genuine grid-centering
    offset gives a straight-line ramp through the origin; aliasing gives phase noise with no
    coherent ramp. Un-shell-averaged deliberately (a shell average over many directions can
    partially self-cancel a coherent, axis-symmetric offset's own phase -- see module docstring)."""
    f_ref = onp.asarray(jnp.fft.rfftn(A_ref_grids[axis_force]))
    f_test = onp.asarray(jnp.fft.rfftn(A_test_grids[axis_force]))
    cross = f_test * onp.conj(f_ref)
    k_f = 2 * onp.pi / boxsize
    n_half = res // 2
    # rfftn output shape (res, res, res//2+1); axis order (kx, ky, kz>=0). Line along kx: iy=iz=0.
    if axis_k == "x":
        line = cross[1:n_half, 0, 0]
        k_line = onp.arange(1, n_half) * k_f
    elif axis_k == "z":
        line = cross[0, 0, 1:n_half]
        k_line = onp.arange(1, n_half) * k_f
    else:
        raise ValueError(axis_k)
    phase = onp.angle(line)
    mag_ref = onp.abs(f_ref[1:n_half, 0, 0] if axis_k == "x" else f_ref[0, 0, 1:n_half])
    return k_line, phase, mag_ref


def main():
    print_nyquist_arithmetic()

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

    A_matched = long_range_force_matched_grid(delta_fine, BOXSIZE, DX_FINE, MU_1, dtype_num=64)

    bin_edges = onp.linspace(2 * K_F, 0.75, N_BINS + 1)

    all_results = {}
    grids_by_family = {}
    for family in ["sinc", "tsc", "pcs"]:
        A_tel = long_range_force_telescoped_grid(
            delta_fine, BOXSIZE, MU_1, MU_0, FACTOR_A, FACTOR_B, RES_PM,
            kernel_family=family, half_width=HALF_WIDTH, dtype_num=64)
        grids_by_family[family] = A_tel
        rows = k_resolved_comparison(A_tel, A_matched, BOXSIZE, RES_PM, N_BINS, bin_edges,
                                     label=f"kernel_family={family}")
        all_results[family] = {"rows": rows}

    print("\n=== phase-ramp check (point 3): arg(cross-spectrum) along kx-axis line, x-component of force ===")
    phase_results = {}
    for family in ["sinc", "tsc", "pcs"]:
        k_line, phase, mag_ref = phase_ramp_check(grids_by_family[family], A_matched, BOXSIZE, RES_PM,
                                                  axis_force=0, axis_k="x")
        # crude linear-ramp diagnostic: fit phase = slope*k (unwrap first), report slope + residual std
        unwrapped = onp.unwrap(phase)
        slope, intercept = onp.polyfit(k_line, unwrapped, 1)
        resid_std = float(onp.std(unwrapped - (slope * k_line + intercept)))
        print(f"family={family:5s}  fitted ramp slope={slope:+.5f} (implied offset={slope:+.5f} "
             f"box-units)  intercept={intercept:+.4f}  residual_std={resid_std:.4f}")
        print(f"  first 8 (k, phase[rad]): " +
             ", ".join(f"({k_line[i]:.4f},{phase[i]:+.3f})" for i in range(min(8, len(k_line)))))
        print(f"  last 8  (k, phase[rad]): " +
             ", ".join(f"({k_line[i]:.4f},{phase[i]:+.3f})" for i in range(max(0, len(k_line) - 8), len(k_line))))
        phase_results[family] = {"k_line": k_line.tolist(), "phase": phase.tolist(),
                                 "ramp_slope": float(slope), "ramp_intercept": float(intercept),
                                 "resid_std": resid_std}

    with open(RESULTS_DIR / "decisive_force_path_test.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "factor_a": FACTOR_A, "factor_b": FACTOR_B,
                              "half_width": HALF_WIDTH, "mu_1": MU_1, "mu_0": MU_0,
                              "k_nyq_a": K_NYQ_A, "k_nyq_b": K_NYQ_B, "k_nyq_fine": K_NYQ_FINE},
                  "results": all_results, "phase_ramp": phase_results}, f, indent=2)
    print(f"\nSaved {RESULTS_DIR / 'decisive_force_path_test.json'}")


if __name__ == "__main__":
    main()
