"""E2 (per direct user critique of §8/§9): does TRUE diffeomorphism composition -- X_n(q) =
X_{n-1}(q) + Delta_Psi_n(X_{n-1}(q)), each RAW/unsmoothed per-step increment interpolated onto the
ALREADY-DEFORMED coordinate, not evaluated at the fixed Lagrangian label q -- give a positive
composite Jacobian with ZERO smoothing, unlike §4.6's own "running sum" construction (which
evaluates every Delta_Psi_n at q, and which the critique correctly identifies as an
IMPLEMENTATION CHOICE, not a mathematical necessity of "composition")?

Mechanism (critique, verified independently): for f=id+u, g=id+v near-identity diffeomorphisms,
f∘g is ALWAYS a diffeomorphism, with J_composite(q) = Prod_n J_n(X_{n-1}(q)) > 0 by construction,
PROVIDED each individual J_n(x) > 0 for every x its own argument can take -- which §4.4 already
measured directly (min J_s ~0.31 at every step for the UNSMOOTHED per-step ZA increment, 5/6 clean
for 2LPT). The "running sum" construction (§4.6) evaluates every Delta_Psi_n at the FIXED q, which
is NOT functional composition -- it discards the very mechanism that guarantees positivity.

This script builds Psi_composite geometry-only (no dynamics, no CG solve, no residual xi) via true
composition of the RAW (unsmoothed) 2LPT increments across the fiducial N_p=6 schedule, then reports
exactly what the critique specifies:
  - min J of the composite (PASS criterion: > 0, treat any violation as an interpolation bug)
  - percentiles of J^(-1/3) (standard LPT-convergence diagnostic)
  - eta = F^-1 @ (Psi_full - Psi_composite) (the same Cramer's-rule construction already validated
    in lpt_mesh_viability_v2/lpt_mesh_deposit -- Psi_full is the STANDARD, exact, unsmoothed 2LPT
    displacement at a_end, matching what "arm1"/production actually tracks)
  - max|eta|/dx and frac(|eta|/dx > 1) (PASS criterion: < 1 for > 99% of cells)

Interpolation uses `discodj.gather(..., worder=2)` -- the SAME trilinear/CIC convention as V1's own
deposit, applied here to interpolate a MESH FIELD (Delta_Psi_n, a function of q) onto an arbitrary
continuous position (X_{n-1}(q)), exactly the "one trilinear interpolation of a mesh-sized array
per step" the critique names as the genuinely new (and previously unbuilt) piece.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import gather as discodj_gather

from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule
from hyppm.ic.local_2lpt import fft_2lpt

from lpt_mesh_viability import DEFAULT_COSMO_KWARGS, Z_INIT_DEFAULT, build_delta_ini_fiducial
from lpt_mesh_dynamics import RES, BOXSIZE, DX, N_P, grad_axis, build_q_grid

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def gather_vector_field(field_grid, positions_flat, n_part, res, boxsize):
    """Interpolate a (res,res,res,3) mesh field onto arbitrary continuous positions, one Cartesian
    component at a time, via discodj.gather(worder=2) -- the SAME kernel V1's own deposit uses."""
    return jnp.stack([
        discodj_gather(field_grid[..., i], positions_flat, n_part_tot=n_part, res=res,
                       boxsize=boxsize, dtype_num=64, worder=2)
        for i in range(3)], axis=-1)


def build_true_composite(cosmo, q_grid, psi_1, psi_2_ex, n_steps, order="2lpt"):
    """Psi_composite(a_n) built via TRUE diffeomorphism composition of the RAW (unsmoothed) 2LPT
    increments -- returns Psi_composite at EVERY step boundary (list, length n_steps+1, index 0 is
    zero/a_ini) so the dynamical loop can later use per-step midpoint values built the same way."""
    res = q_grid.shape[0]
    n_part = res ** 3
    schedule = bullfrog_schedule(cosmo, 1.0 / (1.0 + Z_INIT_DEFAULT), 1.0, n_steps)
    all_a = schedule["all_a"]
    all_D = schedule["all_D"]

    Psi_composite = jnp.zeros_like(q_grid)
    history = [Psi_composite]
    for n in range(n_steps):
        D_n = float(all_D[n]); D_np1 = float(all_D[n + 1])
        a_n = float(all_a[n]); a_np1 = float(all_a[n + 1])
        E_n = float(forcesplit.growth_E(cosmo, a_n))
        E_np1 = float(forcesplit.growth_E(cosmo, a_np1))
        dD = D_np1 - D_n
        dE = (E_np1 - E_n) if order == "2lpt" else 0.0
        Delta_Psi_n_grid = dD * psi_1 + (dE * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)

        X_prev = jnp.mod((q_grid + Psi_composite).reshape(-1, 3), BOXSIZE)
        Delta_gathered = gather_vector_field(Delta_Psi_n_grid, X_prev, n_part, res, BOXSIZE).reshape(res, res, res, 3)
        Psi_composite = Psi_composite + Delta_gathered
        history.append(Psi_composite)
        print(f"  step {n+1}/{n_steps} a={a_np1:.4f}: dD={dD:.4f} dE={dE:.4f} "
             f"rms(Delta_gathered)={float(jnp.sqrt(jnp.mean(Delta_gathered**2))):.4e}", flush=True)
    return history, schedule


def jacobian_of(Psi_s, dx):
    F = [[(1.0 if i == a else 0.0) + grad_axis(Psi_s[..., i], dx, a) for a in range(3)] for i in range(3)]
    (F00, F01, F02), (F10, F11, F12), (F20, F21, F22) = F
    J = (F00 * (F11 * F22 - F12 * F21) - F01 * (F10 * F22 - F12 * F20)
        + F02 * (F10 * F21 - F11 * F20))
    return J, (F00, F01, F02, F10, F11, F12, F20, F21, F22)


def eta_from_F(F_tuple, J, xi, dx):
    """Cramer's rule: eta = F^-1 @ xi, same convention as lpt_mesh_viability_v2.F_and_eta_from_Psi."""
    F00, F01, F02, F10, F11, F12, F20, F21, F22 = F_tuple
    J_safe = jnp.where(J != 0, J, 1.0)
    x0, x1, x2 = xi[..., 0], xi[..., 1], xi[..., 2]
    eta0 = (x0 * (F11 * F22 - F12 * F21) - F01 * (x1 * F22 - F12 * x2)
           + F02 * (x1 * F21 - F11 * x2)) / J_safe
    eta1 = (F00 * (x1 * F22 - F12 * x2) - x0 * (F10 * F22 - F12 * F20)
           + F02 * (F10 * x2 - x1 * F20)) / J_safe
    eta2 = (F00 * (F11 * x2 - x1 * F21) - F01 * (F10 * x2 - x1 * F20)
           + x0 * (F10 * F21 - F11 * F20)) / J_safe
    return jnp.stack([eta0, eta1, eta2], axis=-1)


def main(order="2lpt", n_steps=N_P, seed=0):
    t0 = time.time()
    dj_cosmo = DiscoDJ(dim=3, res=4, boxsize=BOXSIZE, cosmo=DEFAULT_COSMO_KWARGS, precision="double").with_timetables()
    delta_ini = build_delta_ini_fiducial(RES, BOXSIZE, DEFAULT_COSMO_KWARGS, seed=seed)
    psi_1, psi_2_ex = fft_2lpt(delta_ini, BOXSIZE)
    q_grid = build_q_grid(RES, BOXSIZE)
    print(f"IC built, {time.time()-t0:.1f}s", flush=True)

    print(f"\n=== E2 geometry-only: TRUE composition, order={order}, n_steps={n_steps} ===", flush=True)
    history, schedule = build_true_composite(dj_cosmo.cosmo, q_grid, psi_1, psi_2_ex, n_steps, order=order)
    Psi_composite_final = history[-1]

    J, F_tuple = jacobian_of(Psi_composite_final, DX)
    min_J = float(J.min())
    Jm13 = onp.asarray(J) ** (-1.0 / 3.0)
    percentiles = [1, 5, 25, 50, 75, 95, 99]
    Jm13_pcts = {p: float(onp.percentile(Jm13, p)) for p in percentiles}
    n_negative = int(onp.sum(onp.asarray(J) <= 0))

    print(f"\nmin J (composite) = {min_J:.6f}   n_negative_cells = {n_negative} / {RES**3}", flush=True)
    print(f"J^(-1/3) percentiles: {Jm13_pcts}", flush=True)

    # eta = F^-1 @ (Psi_full - Psi_composite), Psi_full = STANDARD exact unsmoothed 2LPT displacement.
    D_end = float(schedule["all_D"][-1]); a_end = float(schedule["all_a"][-1])
    E_end = float(forcesplit.growth_E(dj_cosmo.cosmo, a_end)) if order == "2lpt" else 0.0
    Psi_full = D_end * psi_1 + (E_end * psi_2_ex if order == "2lpt" else 0.0 * psi_2_ex)
    xi_geom = Psi_full - Psi_composite_final
    eta = eta_from_F(F_tuple, J, xi_geom, DX)
    eta_over_dx = jnp.linalg.norm(eta, axis=-1) / DX
    max_eta_over_dx = float(eta_over_dx.max())
    frac_over_1 = float(jnp.mean((eta_over_dx > 1.0).astype(jnp.float64)))
    frac_over_05 = float(jnp.mean((eta_over_dx > 0.5).astype(jnp.float64)))

    print(f"\nmax|eta|/dx = {max_eta_over_dx:.4f}   frac(|eta|/dx>1.0) = {frac_over_1*100:.4f}%   "
         f"frac(|eta|/dx>0.5) = {frac_over_05*100:.4f}%", flush=True)
    print(f"PASS criteria: min_J>0 -> {'PASS' if min_J > 0 else 'FAIL'};  "
         f"frac(eta/dx<1)>99% -> {'PASS' if (1-frac_over_1) > 0.99 else 'FAIL'}", flush=True)

    out = dict(order=order, n_steps=n_steps, seed=seed, min_J=min_J, n_negative_cells=n_negative,
              Jm13_percentiles=Jm13_pcts, max_eta_over_dx=max_eta_over_dx,
              frac_eta_over_1=frac_over_1, frac_eta_over_05=frac_over_05)
    with open(RESULTS_DIR / f"lpt_mesh_true_composition_{order}.json", "w") as f:
        json.dump(out, f, indent=2)
    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    return out


if __name__ == "__main__":
    main(order="za")
    main(order="2lpt")
