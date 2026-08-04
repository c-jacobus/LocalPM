"""Decisive, non-dynamical structural test: replace the hyperbolic residual solve with its own
EXACT cs->infinity limit (an algebraic solve of the SAME compact-Laplacian steady-state equation
`apply_laplacian(phi_res) = delta_res`, done once per BullFrog step instead of subcycled damped-wave
dynamics), then run the ordinary comparison against DISCO-DJ's own FFT reference.

Why this test, and not just cranking cs up in the real solver: cranking cs up still leaves (a) finite
relaxation within each BullFrog step's subcycle window and (b) the frozen-source approximation. This
script removes ALL of that -- each step's residual potential is the EXACT steady-state solution for
that step's frozen source, using hyppm's own compact 7-point Laplacian (so it stays faithful to the
solver's actual discretization, not a continuum/spectral Laplacian) and hyppm's own local
central-difference gradient for force extraction (DESIGN.md's non-negotiable). If mismatch with the
reference REMAINS large here, the hyperbolic solver's finite-cs dynamics is exonerated and the cause
is structural (force-splitting recombination, CIC deposition, gradient/Laplacian discretization, or
genuine chaotic sensitivity to using a real-space-local vs FFT-spectral force). If mismatch shrinks
close to the target here, finite-cs relaxation IS the bottleneck and a real cs scan should locate a
practical operating point.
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
from discodj.core.grids import get_fourier_grid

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


def compact_laplacian_solve(delta_res, dx, boxsize):
    """Exact steady state of hyppm's OWN compact 7-point Laplacian: apply_laplacian(phi) = delta_res.

    Same zero-mode projection as hyperbolic.step (DESIGN.md sec 5): the mean is unphysical
    residual-CIC shot noise, not a real mode, so it is dropped before solving and the zero mode
    of the Green's function is set to zero.
    """
    dtype_num = 64 if delta_res.dtype == jnp.float64 else 32
    k_vecs = get_fourier_grid(delta_res.shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    symbol = sum(-4.0 / dx ** 2 * jnp.sin(kv * dx / 2.0) ** 2 for kv in k_vecs)
    delta_res = delta_res - jnp.mean(delta_res)
    fdelta = jnp.fft.rfftn(delta_res)
    inv_symbol = jnp.where(symbol != 0, 1.0 / symbol, 0.0)
    fphi = inv_symbol * fdelta
    return jnp.fft.irfftn(fphi, s=delta_res.shape)


def run_instantaneous(cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm, a_ini, a_end,
                      n_bullfrog_steps, dtype_num=64, worder=2):
    """driver.run's loop, with field_subcycle replaced by the exact compact-Laplacian steady state.

    No cs, tau, m_n, or deta bookkeeping at all -- there is no time-stepped field dynamics left to
    configure. This IS the cs -> infinity, zero-relaxation-lag, zero-frozen-source-staleness limit
    of the real solver (one exact solve per BullFrog step instead of m_n damped-wave substeps).
    """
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

        x, pi = driver.bullfrog_kick_forward(x, pi, q, D_mid, E_mid, grad_phi_ini, grad_inv_mu2, phi_res,
                                             dx, boxsize, res_pm, alpha_n, beta_n, ddrift1_n, ddrift2_n,
                                             dtype_num=dtype_num, worder=worder)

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

    print("=== running instantaneous (cs->inf) ablation ===")
    out_ours = run_instantaneous(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P)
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
    print(f"--- instantaneous (cs->inf) residual vs DISCO-DJ FFT reference (wall_time={time.time()-t0:.1f}s) ---")
    for k, v in summary.items():
        print(f"  {k}: max_1-r(k)={v['max_1-r(k)']:.5f}  max_|P_ratio-1|={v['max_|P_ratio-1|']:.5f}")

    with open(RESULTS_DIR / "elliptic_limit.json", "w") as f:
        json.dump({"summary": summary}, f, indent=2)


if __name__ == "__main__":
    main()
