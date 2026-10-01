"""MOVING_MESH_IMPLEMENTATION.md §6.2 -- the self-correction check ("the result that makes small
budgets safe"). Per the brief: measure, per BullFrog step, (a) the INJECTED RESIDUAL of that step's
own field solve (how far phi is from the true elliptic target after its own truncated substep
budget) and (b) the ACCUMULATED ERROR between a truncated-budget ("warm") trajectory and the
full-budget ("exact") trajectory, with BOTH evolved particle distributions compared at the SAME
steps (not just potential representation). Expected result, if this project's own solver behaves
like the paper's: the injected residual stays LARGER (5-10x) than the accumulated trajectory error
throughout, and the accumulated error SATURATES rather than growing without bound -- meaning a
small, truncated substep budget doesn't compound into an ever-worsening trajectory.

Reimplements the BullFrog loop directly (reusing `driver.field_subcycle`/`hyperbolic`/`kernelsplit`
unmodified) rather than modifying `driver.run_no_split`, purely to expose the per-step injected
residual as a diagnostic -- `run_no_split` itself is untouched.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, hyperbolic, kernelsplit
from hyppm.operators import apply_laplacian
from hyppm.ic.local_2lpt import fft_2lpt
from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
CS = 1.0
K_SPLIT_HINT = 2 * onp.pi / BOXSIZE * 2


def run_with_diagnostics(cosmo, q, gpi, ginv, n_p, budget_frac):
    """Reimplements run_no_split's own loop, tracking per-step injected residual and returning the
    FULL per-step position history (matching `collect_all=True`'s own convention). `budget_frac`
    scales the substep COUNT while keeping `deta` FIXED at the CFL-safe value (NOT proportionally
    increasing deta to cover the same elapsed time in fewer steps -- that hits this project's own
    already-documented CFL instability wall, mult<=0.88 -> NaN, a different and already-answered
    question). Truncating `m_n` at fixed safe `deta` instead covers LESS of the step's own required
    elapsed time -- a genuinely different, stability-safe axis, closer to what a warm-started
    predictor could plausibly compensate for."""
    dx = BOXSIZE / RES_PM
    tau = float(hyperbolic.critical_damping(CS, K_SPLIT_HINT))
    schedule = driver.bullfrog_schedule(cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, n_p)
    m_n_full, deta_n_full = driver.subcycle_counts(cosmo, schedule["all_a"], dx, CS, safety=0.9)
    m_n = [max(4, int(round(m * budget_frac))) for m in m_n_full]
    deta_n = onp.asarray(deta_n_full)  # FIXED at the safe per-substep value; m_n alone is truncated

    n_part = q.shape[0]
    shape = (RES_PM,) * 3
    x, pi = driver.initial_state(cosmo, q, gpi, ginv, 1.0 / (1.0 + Z_INIT_DEFAULT))

    mesh0 = jnp.zeros(shape, dtype=jnp.float64)
    delta0 = scatter(mesh0, x, n_part, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, BOXSIZE)
    phi_prev = phi

    residuals = []
    positions = []
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=jnp.float64)
        delta_actual = scatter(mesh0, x_mid, n_part, RES_PM, BOXSIZE, dtype_num=64, worder=2)

        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, dx, float(deta_n[n]),
                                              CS, tau, int(m_n[n]))

        # injected residual: how far is phi from the TRUE elliptic target laplacian(phi)=delta_res?
        delta_res = delta_actual - jnp.mean(delta_actual)
        resid = float(jnp.linalg.norm(apply_laplacian(phi, dx) - delta_res) / jnp.linalg.norm(delta_res))
        residuals.append(resid)

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, dx, BOXSIZE, RES_PM, dtype_num=64, worder=2)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
        positions.append(onp.asarray(x))

    return dict(residuals=residuals, positions=positions, m_n=m_n)


def main(n_p=10, budget_frac_warm=0.1, seed=0):
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    idx = onp.arange(RES) * (BOXSIZE / RES)
    qx, qy, qz = onp.meshgrid(idx, idx, idx, indexing="ij")
    q = jnp.asarray(onp.stack([qx, qy, qz], axis=-1).reshape(-1, 3))
    gpi = psi_1.reshape(-1, 3)
    ginv = psi_2_ex.reshape(-1, 3)

    print(f"=== exact (full CFL budget), n_p={n_p} ===", flush=True)
    t0 = time.time()
    out_exact = run_with_diagnostics(dj_cosmo.cosmo, q, gpi, ginv, n_p, 1.0)
    print(f"  done, {time.time()-t0:.1f}s, m_n={out_exact['m_n']}", flush=True)

    print(f"\n=== warm (truncated to {budget_frac_warm}x CFL budget), n_p={n_p} ===", flush=True)
    t0 = time.time()
    out_warm = run_with_diagnostics(dj_cosmo.cosmo, q, gpi, ginv, n_p, budget_frac_warm)
    print(f"  done, {time.time()-t0:.1f}s, m_n={out_warm['m_n']}", flush=True)

    print("\n=== per-step comparison ===", flush=True)
    rows = []
    for n in range(n_p):
        pos_exact = out_exact["positions"][n]
        pos_warm = out_warm["positions"][n]
        acc_err = float(onp.linalg.norm(pos_warm - pos_exact) / onp.linalg.norm(pos_exact))
        row = dict(step=n, injected_residual_exact=out_exact["residuals"][n],
                  injected_residual_warm=out_warm["residuals"][n], accumulated_trajectory_error=acc_err)
        rows.append(row)
        print(f"  step {n}: injected_residual(exact)={row['injected_residual_exact']:.4e}  "
             f"injected_residual(warm)={row['injected_residual_warm']:.4e}  "
             f"accumulated_trajectory_error={acc_err:.4e}  "
             f"ratio(injected_warm/accumulated)={row['injected_residual_warm']/max(acc_err,1e-300):.2f}",
             flush=True)

    with open(RESULTS_DIR / "track_a_self_correction.json", "w") as f:
        json.dump(dict(n_p=n_p, budget_frac_warm=budget_frac_warm, rows=rows), f, indent=2)
    print("\nDONE", flush=True)
    return rows


if __name__ == "__main__":
    main()
