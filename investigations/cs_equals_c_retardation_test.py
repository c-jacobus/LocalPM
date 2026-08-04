"""Verify the user's proposed cs=c retardation-error claim directly (not just trust the naive
(H/(cs k))^2 formula, which earlier sessions found has a real ~50-70% systematic deviation from
measured error even at tau=0 -- RESULTS.md's Gate B tau=0 confirmatory test). Same decoupled
field-only methodology as investigate_gate_b_fieldonly_tau0.py (no BullFrog, no particles -- an
exact analytically-known linear growth history delta_target(a) drives hyperbolic.step directly),
but at cs=1.0 (=c in these units) instead of the project's usual cs=c/10..c/100 range, both
undamped (tau=0, the pure retardation-error question) and lightly damped (tau=2*c*k_F, the user's
proposed fix for the source-interpolation transient between BullFrog deposits).
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.cosmology.cosmology import Cosmology

from hyppm import operators, hyperbolic, driver, diagnostics

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))
RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results")

RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49
A_INI = 1.0 / (Z_INIT + 1)
A_END = 1.0
SEED = 0
K_F = 2 * onp.pi / BOXSIZE


def build_a_of_eta(cosmo, a_ini, a_end, n_grid=6000):
    a_grid = onp.geomspace(a_ini, a_end, n_grid)
    d_etas = driver.conformal_time_increments(cosmo, a_grid, n_sub=8)
    eta_grid = onp.concatenate([[0.0], onp.cumsum(d_etas)])
    return a_grid, eta_grid


def main():
    cosmo = Cosmology(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, sigma8=0.8105, n_s=0.96822, dtype_num=64)
    cosmo = cosmo.compute_timetables(None)
    dx = BOXSIZE / RES_PM

    a_grid, eta_grid = build_a_of_eta(cosmo, A_INI, A_END)
    eta_total = float(eta_grid[-1])
    print(f"eta_total = {eta_total:.3f}")

    def a_of_eta(eta):
        return float(onp.interp(eta, eta_grid, a_grid))

    D_ini = float(cosmo.Dplus(A_INI))
    rng = onp.random.default_rng(SEED)
    delta0 = jnp.asarray(rng.normal(size=(RES_PM, RES_PM, RES_PM)))
    delta0 = delta0 - jnp.mean(delta0)

    def delta_target(a):
        D = float(cosmo.Dplus(a))
        return delta0 * (D / D_ini)

    cs = 1.0
    results = {}
    for tau_label, tau in [("tau=0", 0.0), ("tau=2c*k_F", 2.0 * cs * K_F)]:
        deta_max = float(hyperbolic.max_stable_deta(dx, cs, safety=0.9))
        m = int(onp.ceil(eta_total / deta_max))
        deta = eta_total / m
        print(f"\n{tau_label}: cs={cs}, m={m} substeps, deta={deta:.4f}, tau={tau:.6e}, tau*deta={tau*deta:.4f}")

        phi0 = driver.fft_poisson_solve(delta_target(A_INI), BOXSIZE)
        phi, phi_prev = phi0, phi0

        eta_cur = 0.0
        for _ in range(m):
            a_now = a_of_eta(eta_cur)
            delta_res = delta_target(a_now)
            phi, phi_prev = hyperbolic.step(phi, phi_prev, delta_res, dx, deta, cs, tau)
            eta_cur += deta

        delta_final = delta_target(A_END)
        delta_hyp_eff = operators.apply_laplacian(phi, dx)

        k, t_k, n_modes = diagnostics.transfer_function(delta_hyp_eff, delta_final, BOXSIZE)
        _, err_k, _ = diagnostics.fractional_growth_error(delta_hyp_eff, delta_final, BOXSIZE)

        predicted_undamped = (1.0 / (driver.HUBBLE_DISTANCE * cs * onp.asarray(k))) ** 2
        gamma = 1.0 / driver.HUBBLE_DISTANCE
        predicted_damped = (gamma ** 2 + tau * gamma) / (cs * onp.asarray(k)) ** 2

        valid = onp.asarray(n_modes) > 0
        k_v = onp.asarray(k)[valid]
        err_v = onp.asarray(err_k)[valid]
        pred_u_v = predicted_undamped[valid]
        pred_d_v = predicted_damped[valid]

        rows = [{"k": float(k_v[i]), "measured_error": float(err_v[i]),
                "predicted_undamped": float(pred_u_v[i]), "predicted_damped": float(pred_d_v[i])}
               for i in range(len(k_v))]

        print(f"{'k':>10} {'measured':>12} {'pred_undamped':>14} {'pred_damped':>14}")
        for r in rows[:15]:
            print(f"{r['k']:10.4f} {r['measured_error']:12.3e} {r['predicted_undamped']:14.3e} {r['predicted_damped']:14.3e}")

        results[tau_label] = {"cs": cs, "tau": tau, "m_substeps": m, "deta": deta, "rows": rows}

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "cs_equals_c_retardation.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(RESULTS_DIR / "cs_equals_c_retardation.json", "w") as f:
        json.dump(results, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
