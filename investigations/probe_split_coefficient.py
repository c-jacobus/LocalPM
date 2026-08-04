"""Two prior tests (probe_elliptic_limit.py, probe_fully_spectral_split.py) showed the mismatch vs
the DISCO-DJ FFT reference is UNCHANGED whether the residual channel is solved via the hyperbolic
dynamics, an exact compact-Laplacian steady state, or a fully spectral (FFT-consistent) solve --
0.715 / 0.715 / 0.715 (max 1-r(k), k<0.75) in all three cases. The residual channel's own
discretization is exonerated. What's left is the force SPLIT itself:

    A_2lpt = D * grad_phi_ini + (E - D^2) * grad_inv_mu2      [Rampf, List & Hahn Eq 3.13]
    delta_2lpt (subtracted from delta_actual to form the residual source) uses
    x_2lpt = q + D * grad_phi_ini + E * grad_inv_mu2           [psi_2lpt, E not E-D^2]

The quadratic term's coefficient DIFFERS between the force (E-D^2) and the density/position used to
form the residual source (E) -- by design, per DESIGN.md/RLH: this accounts for the Jacobian of the
Lagrangian-to-Eulerian map, needed for BullFrog's own alpha+beta=1 exactness. Gate C validated this
exact formula to 1.7e-4 at z=16 (quasi-linear regime, where the 2nd-order term itself is small so an
error in ITS coefficient would be doubly suppressed). This script tests directly, at z=0 (fully
nonlinear), whether that specific coefficient choice is responsible for any of the observed mismatch,
by ablating it three ways and rerunning the same comparison used throughout this investigation.
Uses the exact compact-Laplacian elliptic limit throughout (shown equivalent to the real finite-cs
solver and to the fully spectral solve) to isolate the coefficient's effect from any residual-channel
discretization question, already answered.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics
from probe_elliptic_limit import compact_laplacian_solve

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/ksplit_probe")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
RES_PM = 192
N_P = 6
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)
SEED = 0


def acc_2lpt_variant(D, E, grad_phi_ini, grad_inv_mu2, mode):
    if mode == "baseline":       # (E - D^2): RLH Eq 3.13, the production formula
        coeff2 = E - D ** 2
    elif mode == "match_density":  # E: matches psi_2lpt's own coefficient (no Jacobian correction)
        coeff2 = E
    elif mode == "zel_only":       # drop the quadratic term from the FORCE entirely (1LPT force,
        coeff2 = 0.0               # but residual density subtraction still uses the full 2LPT x_2lpt)
    else:
        raise ValueError(mode)
    return D * grad_phi_ini + coeff2 * grad_inv_mu2


def run_variant(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
               n_bullfrog_steps, mode, dtype_num=64, worder=2):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=dtype_num)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    for n in range(n_bullfrog_steps):
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        a_mid = float(forcesplit.a_of_D(cosmo, D_mid))
        E_mid = forcesplit.growth_E(cosmo, a_mid)

        x_mid = x + ddrift1_n * pi
        delta_res = forcesplit.residual_density(x_mid, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2,
                                                boxsize, res_pm, dtype_num=dtype_num, worder=worder)
        phi_res = compact_laplacian_solve(delta_res, dx, boxsize).astype(dtype)
        ahyp = forcesplit.hyperbolic_acceleration(phi_res, x_mid, dx, boxsize, res_pm,
                                                  dtype_num=dtype_num, worder=worder)
        a2 = acc_2lpt_variant(D_mid, E_mid, grad_phi_ini, grad_inv_mu2, mode)
        A_mid = a2 + ahyp
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def summarize(delta_ours, delta_fft):
    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft
    out = {}
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        out[f"k<{kt}"] = {
            "max_1-r(k)": float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else None,
            "max_|P_ratio-1|": float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else None,
        }
    return out


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q, dtype=jnp.float64).reshape(-1, 3)
    grad_phi_ini_mesh, grad_inv_mu2_mesh = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini_mesh, dtype=jnp.float64).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2_mesh, dtype=jnp.float64).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)
    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    results = {}
    for mode in ["baseline", "match_density", "zel_only"]:
        t0 = time.time()
        print(f"=== running variant mode={mode} ===")
        out_ours = run_variant(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P, mode)
        pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)
        delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
        summary = summarize(delta_ours, delta_fft)
        results[mode] = summary
        print(f"--- mode={mode} (wall_time={time.time()-t0:.1f}s) ---")
        for k, v in summary.items():
            print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "split_coefficient_ablation.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
