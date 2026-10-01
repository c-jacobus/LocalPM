"""MOVING_MESH_IMPLEMENTATION.md Track A §6.2 -- corrected observable, per user critique.

The original `track_a_self_correction.py` measured ||pos_warm-pos_exact||/||pos_exact|| (particle
POSITION divergence). The paper's own Appendix A measures the POTENTIAL error,
||phi_warm-phi_exact||/||phi_exact||, with BOTH potentials re-evaluated from their own trajectory's
evolved particle distribution USING THE SAME EXACT SOLVER -- specifically so the comparison
reflects density/force-field divergence between the two trajectories, not the two-time-integral
accumulation that turns even a saturating force error into a growing position error (position is
literally `x = x0 + integral(integral(force))`, so it can grow even when the underlying force
error has stopped growing). These are genuinely different quantities; §6.2's "does not saturate"
finding was a true statement about position error, not a test of the paper's own saturation claim.

Protocol: reuse `track_a_self_correction.run_with_diagnostics`'s own two trajectories (exact,
full CFL budget; warm, 0.1x budget) unmodified -- only the POST-HOC analysis changes. At each
step n, take each trajectory's own saved particle positions `x[n]`, deposit density (worder=2,
matching the dynamics' own convention), and re-solve for phi via a FRESH, cold-started
(FFT-Poisson start), FULL-CFL-budget (`m_n_full[n]` substeps) field solve -- the "same exact
solver" applied identically to both trajectories' own particle snapshots, decoupled from
whatever solve quality either trajectory's own dynamics actually used to get there. Compare the
two re-evaluated potentials both ways: the paper's own real-space relative L2 norm, and (this
project's own standing k-resolved convention) max(1-r)/max|P_ratio-1| in the science band.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import driver, hyperbolic, diagnostics

from track_a_self_correction import (
    RES, RES_PM, BOXSIZE, CS, K_SPLIT_HINT, run_with_diagnostics, main as build_trajectories,
)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
K_SCIENCE = 0.1


def _reevaluate_phi_exact_solver(pos, cosmo, m_n_full_this_step, dx, deta, tau):
    """Fresh, cold-started, FULL-budget field solve from a single particle snapshot -- "the same
    exact solver" applied identically regardless of which trajectory the snapshot came from."""
    n_part_tot = pos.shape[0]
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, jnp.asarray(pos), n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi0 = driver.fft_poisson_solve(delta, BOXSIZE)
    phi, _ = driver.field_subcycle(phi0, phi0, delta, dx, deta, CS, tau, int(m_n_full_this_step))
    return phi, delta


def main(n_p=20, budget_frac_warm=0.1, seed=0):
    dj_cosmo, q, gpi, ginv = None, None, None, None
    # Rebuild the exact IC path identically to track_a_self_correction.main (duplicated on
    # purpose -- keeps this script self-contained and avoids threading extra return values through
    # the original's own signature).
    from discodj import DiscoDJ
    from hyppm.ic.local_2lpt import fft_2lpt
    from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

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
    print(f"  m_n_full={out_exact['m_n']}", flush=True)

    print(f"\n=== warm (truncated to {budget_frac_warm}x CFL budget), n_p={n_p} ===", flush=True)
    out_warm = run_with_diagnostics(cosmo, q, gpi, ginv, n_p, budget_frac_warm)

    dx = BOXSIZE / RES_PM
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))
    schedule = driver.bullfrog_schedule(cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, n_p)
    m_n_full, deta_n_full = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)

    rows = []
    print("\n=== re-evaluating potential from each trajectory's own particle snapshot ===", flush=True)
    for n in range(n_p):
        pos_exact_n = out_exact["positions"][n]
        pos_warm_n = out_warm["positions"][n]

        phi_from_exact, _ = _reevaluate_phi_exact_solver(pos_exact_n, cosmo, m_n_full[n], dx,
                                                         float(deta_n_full[n]), tau)
        phi_from_warm, _ = _reevaluate_phi_exact_solver(pos_warm_n, cosmo, m_n_full[n], dx,
                                                        float(deta_n_full[n]), tau)

        # paper's own real-space relative L2 norm
        real_space_rel_err = float(jnp.linalg.norm(phi_from_warm - phi_from_exact)
                                   / jnp.linalg.norm(phi_from_exact))

        # this project's own standing k-resolved convention, computed on the SAME two fields
        phi_w = onp.asarray(phi_from_warm)
        phi_e = onp.asarray(phi_from_exact)
        k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(phi_w, phi_e, BOXSIZE)
        k_t, p_w, nm_t = diagnostics.power_spectrum(phi_w, BOXSIZE)
        _, p_e, _ = diagnostics.power_spectrum(phi_e, BOXSIZE)
        with onp.errstate(divide="ignore", invalid="ignore"):
            t_k = p_w / p_e
        mask_r_sci = (nm_r > 0) & (k_r <= K_SCIENCE)
        mask_t_sci = (nm_t > 0) & (k_t <= K_SCIENCE)
        max_1mr_sci = float(onp.max(1 - r_k[mask_r_sci])) if onp.any(mask_r_sci) else float("nan")
        max_pdev_sci = float(onp.max(onp.abs(t_k[mask_t_sci] - 1))) if onp.any(mask_t_sci) else float("nan")

        row = dict(step=n, injected_residual_exact=out_exact["residuals"][n],
                  injected_residual_warm=out_warm["residuals"][n],
                  accumulated_position_error=float(
                      onp.linalg.norm(pos_warm_n - pos_exact_n) / onp.linalg.norm(pos_exact_n)),
                  potential_error_realspace=real_space_rel_err,
                  potential_error_max_1mr_sci=max_1mr_sci,
                  potential_error_max_pdev_sci=max_pdev_sci)
        rows.append(row)
        print(f"  step {n}: potential_error(real-space)={real_space_rel_err:.4e}  "
             f"max(1-r) k<0.1={max_1mr_sci:.4e}  max|Pdev| k<0.1={max_pdev_sci:.4e}  "
             f"[position_error={row['accumulated_position_error']:.4e}]", flush=True)

    with open(RESULTS_DIR / "track_a_potential_error.json", "w") as f:
        json.dump(dict(n_p=n_p, budget_frac_warm=budget_frac_warm, rows=rows), f, indent=2)
    print("\nDONE", flush=True)
    return rows


if __name__ == "__main__":
    main()
