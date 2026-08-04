"""Follow-up to probe_elliptic_limit.py's finding that the cs->infinity, zero-lag limit of the
hyperbolic residual channel gives numbers IDENTICAL to the finite-cs baseline (0.71476 vs 0.71473
at k<0.75) -- proving the mismatch has nothing to do with the hyperbolic solver's dynamics at all.

This script asks the next question: is the mismatch caused by the RESIDUAL CHANNEL's own
discretization (compact real-space Laplacian + local gradient, i.e. CIC-consistent but not
FFT-consistent), or is it something even deeper -- the force SPLIT itself (analytic 2LPT term at
the Lagrangian label q, recombined with a residual term) not reproducing the actual instantaneous
Newtonian force, no matter how the residual sub-problem is discretized?

Test: replace BOTH the residual Laplacian solve AND the residual force extraction with DISCO-DJ's
own spectral/FFT operators (continuum Green's function + exact-to-machine-precision ik gradient),
i.e. make the residual channel AS FFT-CONSISTENT AS POSSIBLE (this violates the design's "local
only" mandate -- diagnostic only, never for production). If mismatch STILL persists, the analytic
2LPT + residual recombination itself, not any discretization choice, is structurally different from
the reference's monolithic FFT force.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import inv_laplace_kernel, gradient_kernel

from hyppm import driver, forcesplit, diagnostics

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


def spectral_elliptic_solve_and_force(delta_res, pos, dx, boxsize, res_pm, n_part_tot, dtype_num=64, worder=2):
    """Fully FFT-consistent residual solve + force: continuum Green's function, order-4 spectral
    gradient, gathered onto pos. This is the reference-matched limit of the residual channel --
    diagnostic only (breaks DESIGN.md's local-force mandate)."""
    dim = delta_res.ndim
    k_vecs = get_fourier_grid(delta_res.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    delta_res = delta_res - jnp.mean(delta_res)
    fdelta = jnp.fft.rfftn(delta_res)
    fphi = inv_laplace_kernel(k_vecs, order=0, with_jax=True) * fdelta
    acc_grid = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        acc_grid.append(-jnp.fft.irfftn(grad_k * fphi, s=delta_res.shape))
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


def run_fully_spectral(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                       n_bullfrog_steps, dtype_num=64, worder=2):
    dx = boxsize / res_pm
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part_tot = q.shape[0]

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

        a2 = forcesplit.acc_2lpt(D_mid, E_mid, grad_phi_ini, grad_inv_mu2)
        ahyp = spectral_elliptic_solve_and_force(delta_res, x_mid, dx, boxsize, res_pm, n_part_tot,
                                                 dtype_num=dtype_num, worder=worder)
        A_mid = a2 + ahyp
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return {"pos": x, "pi": pi, "a": float(schedule["all_a"][-1])}


def main():
    t0 = time.time()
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

    print("=== running fully-spectral residual channel (2LPT split still applied) ===")
    out_ours = run_fully_spectral(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P)
    pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)

    print("=== running DISCO-DJ FFT reference ===")
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)

    res_viz = RES
    mesh0 = jnp.zeros((res_viz,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, res_viz, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    summary = {}
    for kt in [0.1, 0.3, 0.5, 0.75, 1.0]:
        mask_r = (n_modes_r > 0) & (k_r <= kt)
        mask_t = (n_modes_t > 0) & (k_t <= kt)
        summary[f"k<{kt}"] = {
            "max_1-r(k)": float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else None,
            "max_|P_ratio-1|": float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else None,
        }
    print(f"--- fully-spectral residual channel vs DISCO-DJ FFT reference (wall_time={time.time()-t0:.1f}s) ---")
    for k, v in summary.items():
        print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "fully_spectral_split.json", "w") as f:
        json.dump({"summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
