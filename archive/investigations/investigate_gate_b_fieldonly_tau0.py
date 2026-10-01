"""Gate B follow-up variant: same as investigate_gate_b_fieldonly.py but with tau=0 (undamped
ablation, DESIGN.md sec 5's own "expose tau=0 as an ablation"). Confirmatory test for the
hypothesis (found by comparing early-start vs late-start a_ini runs) that DESIGN.md's quoted
(H/(cs k))^2 formula omits the damping term's own contribution to the retardation error -- the
full forced-response error for a source growing as e^(gamma eta) through a damped wave equation is
(gamma^2 + tau*gamma)/(cs^2 k^2), and tau = 2 cs k_split is generally LARGER than gamma = H/c for
this project's cs range, so the damping term dominates. With tau=0 this extra term vanishes and
the naive formula should hold much more closely (mod. the free/undamped oscillation this ablation
is documented to introduce).

Gate B follow-up: isolate the hyperbolic FIELD SOLVE's retardation error from any BullFrog
particle/weight coupling.

No particles, no CIC, no BullFrog kick at all. A single density perturbation delta_0(x) (white
noise) is assigned an ANALYTICALLY KNOWN growth history delta_target(a) = delta_0 * D(a)/D(a_ini)
(exact linear theory, computed from cosmo.Dplus -- no simulation needed for this reference). The
hyperbolic solver is driven by this exact, continuously-updated source from a_ini to a_end. At the
end, phi_hyp's implied density (via the SAME discrete Laplacian used everywhere else,
operators.apply_laplacian) is compared to the exact instantaneous target delta_target(a_end).

If DESIGN.md's (H/(cs k))^2 retardation formula holds for the field solve ALONE, it should show up
here cleanly, with no confound from BullFrog's (alpha, beta) weights (which the original Gate B
ablation could not avoid, since it necessarily ran the unsplit force through BullFrog's kick).

tau is set to the same critical-damping default the original Gate B test used (not tau=0): with no
damping, the free/homogeneous wave solution never decays, and the initial warm-start transient
would contaminate the forced-response measurement this test is trying to isolate.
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

RES_PM = 128
BOXSIZE = 1000.0
Z_INIT = 49
A_INI = 1.0 / (Z_INIT + 1)
A_END = 1.0
K_SPLIT_HINT = 0.15
CS_SCAN = [("c/10", 1.0 / 10), ("c/30", 1.0 / 30), ("c/100", 1.0 / 100)]
SEED = 0


def build_a_of_eta(cosmo, a_ini, a_end, n_grid=6000):
    """Dense a(eta) lookup via cumulative conformal time (same physical eta as driver.py)."""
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

    def a_of_eta(eta):
        return float(onp.interp(eta, eta_grid, a_grid))

    D_ini = float(cosmo.Dplus(A_INI))

    rng = onp.random.default_rng(SEED)
    delta0 = jnp.asarray(rng.normal(size=(RES_PM, RES_PM, RES_PM)))
    delta0 = delta0 - jnp.mean(delta0)

    def delta_target(a):
        D = float(cosmo.Dplus(a))
        return delta0 * (D / D_ini)

    results = {}
    for cs_label, cs in CS_SCAN:
        tau = 0.0  # undamped ablation -- see module docstring
        deta_max = float(hyperbolic.max_stable_deta(dx, cs, safety=0.9))
        m = int(onp.ceil(eta_total / deta_max))
        deta = eta_total / m
        print(f"cs={cs_label}: m={m} substeps, deta={deta:.4f}, tau={tau:.6f}, tau*deta={tau*deta:.4f}")

        phi0 = driver.fft_poisson_solve(delta_target(A_INI), BOXSIZE)
        phi, phi_prev = phi0, phi0

        # Plain Python loop (a_of_eta uses onp.interp -- not traceable by lax.scan); m is at most a
        # few hundred here so this is cheap. delta_res^m must be evaluated at phi^m's OWN time
        # (eta_cur, i.e. BEFORE advancing), matching the discrete update's own convention
        # (DESIGN.md sec 5: "phi^{m+1} = [... c_s^2 dt^2 (L phi^m - delta_res^m)] / ..."); the first
        # version of this script evaluated the source one substep ahead of phi^m, which injects a
        # spurious extra lead/lag error into exactly the quantity this test is trying to isolate.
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

        # Predicted (H/(cs k))^2 at a_end=1 (E(1)=1 for flat LCDM, so H/c = 1/HUBBLE_DISTANCE exactly)
        predicted = (1.0 / (driver.HUBBLE_DISTANCE * cs * onp.asarray(k))) ** 2

        valid = onp.asarray(n_modes) > 0
        k_v, err_v, pred_v = onp.asarray(k)[valid], onp.asarray(err_k)[valid], predicted[valid]
        # Compare over the window where predicted is between 1e-3 and 1 (same convention as the
        # original Gate B functional-form check).
        window = (pred_v > 1e-3) & (pred_v < 1.0)
        if onp.any(window):
            rel_dev = onp.abs(err_v[window] - pred_v[window]) / pred_v[window]
            median_rel_dev = float(onp.median(rel_dev))
            max_rel_dev = float(onp.max(rel_dev))
        else:
            median_rel_dev = max_rel_dev = float("nan")

        result = {
            "cs_label": cs_label, "cs": cs, "tau": tau, "m_substeps": m, "deta": deta,
            "k": k_v.tolist(), "measured_error": err_v.tolist(), "predicted_error": pred_v.tolist(),
            "median_rel_dev_in_window": median_rel_dev, "max_rel_dev_in_window": max_rel_dev,
            "n_window_bins": int(onp.sum(window)),
        }
        results[cs_label] = result
        print(f"  k[:6]={k_v[:6]}")
        print(f"  measured[:6]={err_v[:6]}")
        print(f"  predicted[:6]={pred_v[:6]}")
        print(f"  median_rel_dev_in_window={median_rel_dev:.4f}  max={max_rel_dev:.4f}  (n={int(onp.sum(window))})")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_b_fieldonly_tau0.json", "w") as f:
        json.dump(results, f, indent=2)
    with open(RESULTS_DIR / "gate_b_fieldonly_tau0.json", "w") as f:
        json.dump(results, f, indent=2)
    print("DONE")


if __name__ == "__main__":
    main()
