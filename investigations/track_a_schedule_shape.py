"""MOVING_MESH_IMPLEMENTATION.md Track A -- follow-up per user critique: does the SHAPE of the
per-step substep budget (at FIXED total real passes) affect accuracy under the growth-scaled
predictor, and does it affect the `lax.scan` PADDED cost (`N * max(m_n)`, Item 0's own padding
mechanism)?

Motivation (verbatim from the critique): under `lax.scan`, a non-uniform schedule pays for its
own longest step N times, so `budget_frac=0.5`'s own CFL-proportional profile ([484,280,222,192,
177,172], max=484) costs `6*484=2904` padded passes -- almost as much as the FULL unpadded budget
(3055) -- turning the predictor's real 2x pass-count win into an almost-total wash once `lax.scan`
padding is counted. A FLAT schedule (`[255]*6`, same total ~1530) has max=255, so padded=1530 --
IDENTICAL to its own real total, a genuine 1.9x reduction in padded cost at the SAME real budget.

Three arms, same multiset-derived total (~1527-1530), same growth-scaled predictor:
- "cfl_proportional": the natural CFL-derived shape, decreasing with step (early steps need more
  substeps to cover their own longer elapsed conformal time at the CFL-safe deta).
- "reverse_increasing": the EXACT SAME 6 values, reassigned in the OPPOSITE order (increasing with
  step). Isolates ORDERING as the sole variable at fixed real total AND fixed max (a permutation
  cannot change `max(m_n)`, so padded cost is IDENTICAL between these two arms -- only accuracy can
  differ). Mechanism motivating this arm: the growth-scaled predictor removes the LINEAR component
  of each step's own field change, leaving only the nonlinear residual for relaxation to correct;
  nonlinear growth increases with time, so the optimal shape under the predictor may be the
  OPPOSITE of the CFL-proportional one.
- "flat": `[255]*6` (255*6=1530, matching the ~1527-1530 total of the other two arms to within
  rounding). The only arm that also reduces the PADDED cost under `lax.scan`.

Reports, per arm: real total passes, padded total (`6*max(m_n)`, the actual `lax.scan` cost), and
k-resolved accuracy (max(1-r), max|P_ratio-1|) against the SAME E4 matched-operator monolithic
reference used throughout Track A -- both WITH and WITHOUT the growth-scaled predictor, so the
shape x predictor interaction is visible, not just the shape effect in isolation.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, hyperbolic, kernelsplit, forcesplit

from track_a_warm_start_predictor import (
    RES, RES_PM, BOXSIZE, Z_INIT, A_INI, A_END, N_P, SEED, COSMO_KWARGS, DX, CS, K_F,
    K_NYQ_RESPM, K_SCIENCE, E4_TOL_R, E4_TOL_P, _build_dj, _run_monolithic_matched,
    _kresolved_vs_ref,
)

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def _run_with_explicit_schedule(cosmo, q, grad_phi_ini, grad_inv_mu2, m_n, growth_scaled):
    """Same as track_a_warm_start_predictor._run_truncated, but takes an EXPLICIT m_n list
    instead of a budget_frac scalar -- deta_n stays at the CFL-safe value from the full schedule,
    unchanged (only the substep COUNT per step is externally controlled here)."""
    tau = float(hyperbolic.critical_damping(CS, K_F))
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    _, deta_n_full = driver.subcycle_counts(cosmo, schedule["all_a"], DX, CS, safety=0.9)
    deta_n = onp.asarray(deta_n_full)

    n_part_tot = q.shape[0]
    shape = (RES_PM,) * 3
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)

    mesh0 = jnp.zeros(shape, dtype=jnp.float64)
    delta0 = scatter(mesh0, x, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, BOXSIZE)
    phi_prev = phi

    a_prev = A_INI
    for n in range(N_P):
        a_n = float(schedule["all_a"][n + 1])
        if growth_scaled:
            D_n = float(forcesplit.growth_D(cosmo, a_n))
            D_prev = float(forcesplit.growth_D(cosmo, a_prev))
            gscale = D_n / D_prev
            phi = phi * gscale
            phi_prev = phi_prev * gscale
        a_prev = a_n

        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=jnp.float64)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

        phi, phi_prev = driver.field_subcycle(phi, phi_prev, delta_actual, DX, float(deta_n[n]),
                                              CS, tau, int(m_n[n]))

        A_mid = kernelsplit.short_range_acceleration(phi, x_mid, DX, BOXSIZE, RES_PM, dtype_num=64, worder=2)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return onp.asarray(x.reshape(-1, 3))


def main():
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== building matched-operator monolithic reference (full budget) ===", flush=True)
    pos_ref = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    cfl_prop = [484, 280, 222, 192, 177, 172]  # budget_frac=0.5, exact reproduction (sum=1527)
    reverse_inc = list(reversed(cfl_prop))       # SAME multiset, opposite order (sum=1527, max=484)
    flat = [255] * 6                             # sum=1530, max=255

    arms = [("cfl_proportional", cfl_prop), ("reverse_increasing", reverse_inc), ("flat", flat)]

    rows = []
    for shape_name, m_n in arms:
        real_total = int(sum(m_n))
        padded_total = int(N_P * max(m_n))
        for growth_scaled in (False, True):
            pos = _run_with_explicit_schedule(cosmo, q, grad_phi_ini, grad_inv_mu2, m_n, growth_scaled)
            diag = _kresolved_vs_ref(pos, pos_ref, n_part_tot)
            row = dict(shape=shape_name, m_n=m_n, growth_scaled=growth_scaled,
                      real_total=real_total, padded_total=padded_total, **diag)
            rows.append(row)
            label = "growth-scaled" if growth_scaled else "recycling-only"
            print(f"{shape_name:20s} {label:16s} real={real_total:5d} padded={padded_total:5d}  "
                 f"max(1-r) k<=kNyq={diag['max_1mr_full']:.3e} k<0.1={diag['max_1mr_sci']:.3e}  "
                 f"max|Pdev| k<=kNyq={diag['max_pdev_full']:.3e} k<0.1={diag['max_pdev_sci']:.3e}",
                 flush=True)

    with open(RESULTS_DIR / "track_a_schedule_shape.json", "w") as f:
        json.dump(dict(rows=rows, e4_tol_r=E4_TOL_R, e4_tol_p=E4_TOL_P), f, indent=2)
    print("\nDONE", flush=True)
    return rows


if __name__ == "__main__":
    main()
