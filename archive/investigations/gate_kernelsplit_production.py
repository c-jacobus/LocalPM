"""Production-representative accuracy gate (static, no time evolution): how well does the CHEAP
approximation -- coarse-mesh FFT for long range + local damped-wave relaxation (finite n_sub
substeps) for short range, sourced by an exact-by-construction density split (restrict/prolongate,
no fine-mesh FFT) -- reproduce the monolithic exact force, on a realistic nonlinear z=0 snapshot?

Unlike gate_kernelsplit_completeness.py (which is a pure algebra check on the exact spectral
split and passes trivially to float64 precision), this IS a genuine numerical accuracy question:
both the coarse-graining (restrict/prolongate) and the finite-relaxation approximation introduce
real error. This gate quantifies it before committing to a full dynamical run.
"""
import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import hyperbolic
from kernelsplit import (restrict, prolongate, long_range_force_coarse, short_range_relaxation,
                         hyperbolic_acceleration_local, monolithic_force_spectral)

BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES = 256
RES_PM = 192
FACTOR = 4
RES_COARSE = RES_PM // FACTOR
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0

DX = BOXSIZE / RES_PM
RS = FACTOR * DX
R_CUT = 4.5 * RS
N_SUB = int(round(onp.sqrt(3) * R_CUT / DX))
CS = 1.0
SAFETY = 0.9


def main():
    print(f"dx={DX:.4f}  rs={RS:.4f}  r_cut={R_CUT:.4f}  res_coarse={RES_COARSE}  n_sub={N_SUB}")

    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    n_part_tot = RES ** 3

    print("=== getting a realistic z=0 nonlinear snapshot ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos = jnp.asarray(X_final).reshape(-1, 3)

    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_actual = scatter(mesh0, pos, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

    delta_coarse = restrict(delta_actual, FACTOR)
    delta_long_fine = prolongate(delta_coarse, FACTOR)
    delta_short = delta_actual - delta_long_fine
    print(f"delta_actual std={float(jnp.std(delta_actual)):.4f}  "
          f"delta_long std={float(jnp.std(delta_long_fine)):.4f}  "
          f"delta_short std={float(jnp.std(delta_short)):.4f}")

    A_mono = onp.asarray(monolithic_force_spectral(delta_actual, BOXSIZE, pos, RES_PM, n_part_tot,
                                                   dtype_num=64, worder=2, grad_order=4))

    A_long = onp.asarray(long_range_force_coarse(delta_coarse, pos, BOXSIZE, RES_COARSE, n_part_tot,
                                                 dtype_num=64, worder=2, grad_order=4))

    for k_cut_factor in [1.0, 0.5, 2.0]:
        k_cut = k_cut_factor / RS
        tau = float(hyperbolic.critical_damping(CS, k_cut))
        deta = float(hyperbolic.max_stable_deta(DX, CS, safety=SAFETY))
        phi0 = jnp.zeros_like(delta_short)
        phi_short, phi_short_prev = short_range_relaxation(phi0, phi0, delta_short, DX, deta, CS, tau, N_SUB)
        A_short = onp.asarray(hyperbolic_acceleration_local(phi_short, pos, DX, BOXSIZE, RES_PM,
                                                            dtype_num=64, worder=2))
        A_sum = A_long + A_short
        resid = A_sum - A_mono
        rel_resid = onp.linalg.norm(resid, axis=-1) / (onp.linalg.norm(A_mono, axis=-1) + 1e-300)
        print(f"\n-- k_cut = {k_cut_factor}/rs, tau={tau:.5f}, deta={deta:.4f} --")
        print(f"   median rel resid: {onp.median(rel_resid):.4f}   "
              f"90th pct: {onp.percentile(rel_resid, 90):.4f}   max: {onp.max(rel_resid):.4f}")
        print(f"   RMS(A_mono)={onp.sqrt(onp.mean(A_mono**2)):.4f}  "
              f"RMS(A_long)={onp.sqrt(onp.mean(A_long**2)):.4f}  RMS(A_short)={onp.sqrt(onp.mean(A_short**2)):.4f}")


if __name__ == "__main__":
    main()
