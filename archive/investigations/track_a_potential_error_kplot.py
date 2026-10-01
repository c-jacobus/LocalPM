"""Per user critique: §6.2's amplitude split (max|P_ratio-1|=85% at k<0.1 while max(1-r)=6.1e-3 at
step 19) needs the FULL k(k) dependence before being trusted as a finding, not just the max-over-
band scalar -- this project's own standing rule ("don't trust a max-over-k without the
k-dependence"). Re-runs the SAME potential-error trajectories as track_a_potential_error.py (n_p=20,
budget_frac_warm=0.1) but saves the full per-k-bin P_ratio(k)/r(k) arrays at the LAST step (n=19,
the most-diverged point) instead of just the aggregated max.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

from hyppm import driver, hyperbolic, diagnostics

from track_a_self_correction import RES, RES_PM, BOXSIZE, CS, K_SPLIT_HINT, run_with_diagnostics

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")


def _reevaluate_phi_exact_solver(pos, m_n_full_this_step, dx, deta, tau):
    n_part_tot = pos.shape[0]
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, jnp.asarray(pos), n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi0 = driver.fft_poisson_solve(delta, BOXSIZE)
    phi, _ = driver.field_subcycle(phi0, phi0, delta, dx, deta, CS, tau, int(m_n_full_this_step))
    return phi


def main(n_p=20, budget_frac_warm=0.1, seed=0, step_to_plot=19):
    dj_cosmo_obj = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS,
                          precision="double").with_timetables()
    cosmo = dj_cosmo_obj.cosmo
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(RES) * (BOXSIZE / RES)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)

    print(f"=== exact (full CFL budget), n_p={n_p} ===", flush=True)
    out_exact = run_with_diagnostics(cosmo, q, gpi, ginv, n_p, 1.0)
    print(f"\n=== warm (truncated to {budget_frac_warm}x CFL budget), n_p={n_p} ===", flush=True)
    out_warm = run_with_diagnostics(cosmo, q, gpi, ginv, n_p, budget_frac_warm)

    dx = BOXSIZE / RES_PM
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))
    schedule = driver.bullfrog_schedule(cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, n_p)
    m_n_full, deta_n_full = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)

    n = step_to_plot
    phi_exact = _reevaluate_phi_exact_solver(out_exact["positions"][n], m_n_full[n], dx,
                                             float(deta_n_full[n]), tau)
    phi_warm = _reevaluate_phi_exact_solver(out_warm["positions"][n], m_n_full[n], dx,
                                            float(deta_n_full[n]), tau)

    phi_w = onp.asarray(phi_warm)
    phi_e = onp.asarray(phi_exact)
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(phi_w, phi_e, BOXSIZE)
    k_t, p_w, nm_t = diagnostics.power_spectrum(phi_w, BOXSIZE)
    _, p_e, _ = diagnostics.power_spectrum(phi_e, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_w / p_e

    mask_r = nm_r > 0
    mask_t = nm_t > 0
    result = dict(step=n, k_r=k_r[mask_r].tolist(), r_k=r_k[mask_r].tolist(), nm_r=nm_r[mask_r].tolist(),
                 k_t=k_t[mask_t].tolist(), t_k=t_k[mask_t].tolist(), nm_t=nm_t[mask_t].tolist())
    with open(RESULTS_DIR / "track_a_potential_error_kplot.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== step {n}: full k(k) dependence ===", flush=True)
    print(f"{'k':>10s} {'r(k)':>10s} {'n_modes_r':>10s} {'P_ratio':>10s} {'n_modes_t':>10s}", flush=True)
    for i in range(len(k_r[mask_r])):
        if k_r[mask_r][i] <= 0.15:
            print(f"{k_r[mask_r][i]:10.5f} {r_k[mask_r][i]:10.6f} {nm_r[mask_r][i]:10d}", flush=True)
    print("---", flush=True)
    for i in range(len(k_t[mask_t])):
        if k_t[mask_t][i] <= 0.15:
            print(f"{k_t[mask_t][i]:10.5f} {'':>10s} {'':>10s} {t_k[mask_t][i]:10.4f} {nm_t[mask_t][i]:10d}",
                 flush=True)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
