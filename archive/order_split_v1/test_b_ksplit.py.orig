"""Gate B -- retardation error and k_split (DESIGN.md sec 6). THE DECIDING GATE.

Run *unsplit* hyperbolic gravity (no analytic long-range force) from realistic 2LPT initial
conditions at linear amplitude, evolve to a = 1, and measure the transfer function
T(k) = sqrt(P_hyp(k) / P_lin(k)) against the EXACT linear-theory growth (no simulation needed for
the reference field -- see the `gate_b_ics` fixture below for exactly what "no simulation" means
here).

"Unsplit hyperbolic" is produced via driver.run(..., force_kernels=(zeros_like(grad_phi_ini),
zeros_like(grad_inv_mu2))): the real 2LPT kernels still set up the initial positions/momenta, but
the FORCE/residual-density kernels are zeroed, so delta_res = delta_actual (no 2LPT subtraction)
and the force is pure hyperbolic acceleration with no analytic long-range term -- exactly what
"unsplit hyperbolic" means (see driver.run's own docstring).

--- FIX (see RESULTS.md, "Gate B: root cause confirmed") -------------------------------------
DESIGN.md's quoted comparison formula, predicted_error(k) = (H/(cs k))^2, is INCOMPLETE: it is
the retardation error of an UNDAMPED wave equation, but the solver (correctly, per its own spec)
runs with critical damping tau = 2*cs*k_split. Solving the damped driven oscillator
(d^2/deta^2 + tau d/deta) phi = cs^2(L phi - delta) for a source growing as delta ~ delta_0
e^(gamma eta) gives a forced-response error of (gamma^2 + tau*gamma) / (cs k)^2 -- DESIGN.md's
formula is only the gamma^2 (pure wave) term. Confirmed empirically two ways: (1) a
BullFrog-free, particle-free field-solve-only test reproduces the same large mismatch against the
naive formula (ruling out a BullFrog-weight-coupling explanation), and (2) a tau=0 ablation of
that same test brings measured error back in line with the naive formula to within a factor of
~2, vs. 15-45x off with tau at its production default. Since tau/gamma = 90 (cs=c/10), 31
(cs=c/30), 10 (cs=c/100) here, the damping term dominates the error budget across this whole scan
-- this is why the ORIGINAL version of this test's functional-form check failed by 15-45x despite
the implementation being correct. `test_predicted_error_formula_sanity` below still checks the
NAIVE formula against DESIGN.md's own quoted numbers (a units sanity check, unaffected by this
fix); the actual PASS condition 1 comparison now uses the corrected formula.

Also fixed: RES_PM raised from 128 to 256 (matching the particle grid) -- at 128, cs=c/100 (the
smallest cs in the scan) gives subcycle counts as low as 1-2, below driver.subcycle_counts' m_n>=4
floor, so that scan point never produced a result at all. Verified 256 clears the floor
(m_n=[13,7,6,5,5,5]) for all three cs; 128 and 192 do not at n_bullfrog_steps=6.

Also fixed: the functional-form comparison window's Nyquist cap (0.9 -> 0.25 * k_nyquist_pm) and a
genuine, separate bug in `diagnostics.find_k_split` (it searched for the wrong crossing direction
-- see that function's docstring and RESULTS.md for the full story). Both are needed for the
corrected formula's improvement to actually show up in this test's own numbers, not just in the
decoupled field-only diagnostic that first confirmed the fix.

STATUS AFTER FIXES (see RESULTS.md for the full account): the functional-form median relative
deviation dropped from 15-45x (before any of these fixes) to 0.29-0.51 (29-51%) -- consistent with
the decoupled field-only test's 0.46-0.72x, and with the residual gap's own likely cause (the
7-point stencil's discrete Laplacian eigenvalue deviating from continuum -k^2, RESULTS.md).
PASS condition 1 (20% tolerance) is now close but not literally met. `k_split_measured` comes out
`inf` for all three cs even after these fixes and after smoothing the error curve (5-bin trailing
median) to suppress single-realization shot noise -- the (smoothed) error does not stay below 1%
for the remainder of the resolved range for any cs tested here. This is reported honestly rather
than tuned away: extracting a robust, literal "k_split" crossing appears to need averaging over
multiple white-noise realizations to beat down sample variance, which is beyond this fix's scope.
PASS conditions 2 and 3 (which both key off k_split_measured) are therefore not met either.

PASS (DESIGN.md sec 6, all three required):
  1. measured error follows the predicted (gamma^2+tau*gamma)/(cs k)^2 form within 20% over
     roughly a decade in k (corrected formula, see above).
  2. k_split <= 0.15 h/Mpc at cs = c/30 (the design point).
  3. k_split scales as 1/cs across the cs in {c/10, c/30, c/100} scan.

KILL (DESIGN.md sec 6 & 8): k_split > 0.5 h/Mpc at cs = c/30 -- would mean the analytic long-range
term must cover essentially the whole resolved range and the residual channel is empty; the
hyperbolic-solver architecture would be unviable and the whole PROGRAM (not just this gate) should
stop. Reported explicitly in the JSON and in the assertion message, even though it is not modeled
as a pytest xfail.

Writes one JSON per cs value (gate_b_c10.json, gate_b_c30.json, gate_b_c100.json) plus a summary
JSON (gate_b_summary.json) with the cross-cs k_split-vs-cs scaling check and the overall Gate B
verdict.
"""
import json
import os
from pathlib import Path

import numpy as onp
import pytest
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, diagnostics, hyperbolic

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))

# --- Fiducial configuration (DESIGN.md sec 5) ---------------------------------------------------
RES = 256                    # particle / Lagrangian grid resolution (fiducial N)
BOXSIZE = 1000.0              # h^-1 Mpc (fiducial L_box)
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)  # = 1/50
A_END = 1.0
N_BULLFROG_STEPS = 6          # DESIGN.md sec 5: "6 is DISCO-DJ's quoted operating point"
SEED = 0

# Field-mesh resolution for the hyperbolic residual solve. DESIGN.md sec 5 quotes "N_phi ~ 130"
# (from a CFL note at Delta_x = 3.9 h^-1 Mpc). FIXED to 256 (matching the particle grid) -- at 128
# (or 192), cs=c/100's subcycle count fell as low as 1-2 substeps per BullFrog step, below
# driver.subcycle_counts' m_n>=4 floor, so that scan point raised before producing any result. 256
# clears the floor for all three cs values (see module docstring) and, as a side benefit, reduces
# CIC/aliasing noise in this gate's own delta_hyp vs delta_lin_final comparison.
RES_PM = 256

K_SPLIT_HINT = 0.15  # damping hint tau = 2 * cs * k_split_hint (hyperbolic.critical_damping), used
                      # identically for all three cs values scanned below -- it only sets the
                      # solver's damping coefficient, not the k_split *measured* by this gate.

CS_DESIGN_POINT = 1.0 / 30  # cs = c/30 is DESIGN.md's design point; PASS condition 2 applies here.
CS_SCAN = [("c/10", 1.0 / 10), ("c/30", 1.0 / 30), ("c/100", 1.0 / 100)]  # DESIGN.md sec 5 scan

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

K_SPLIT_THRESHOLD = 0.01       # the 1% growth-error crossing that DEFINES k_split (DESIGN.md Gate B)
FUNCTIONAL_FORM_TOL = 0.20     # PASS condition 1: within 20%
FUNCTIONAL_FORM_EPS_HI = 0.3   # upper end of the predicted-error band used to test the functional
                                # form (see the comment in test_ksplit for why 0.3, not ~1)
FUNCTIONAL_FORM_EPS_LO = 1e-3  # lower end -- DESIGN.md's own quoted "~1e-3 at k=0.3" floor for c/30
SCALING_TOLERANCE = 0.40       # PASS condition 3: k_split * cs roughly constant, generous 40% tol.
PASS_K_SPLIT_AT_DESIGN_POINT = 0.15  # PASS condition 2
KILL_K_SPLIT = 0.5                    # KILL threshold at cs = c/30 (DESIGN.md sec 6 & 8)

# Populated by test_ksplit (one entry per cs), consumed by test_ksplit_scaling_summary. Relying on
# default pytest-in-file execution order (parametrized instances run in CS_SCAN order, then the
# summary test) -- no random-order plugin is configured for these gates. The summary test fails
# loudly rather than silently if this assumption is ever violated (e.g. running it in isolation).
_measured_k_split = {}
_functional_form_pass = {}


def test_predicted_error_formula_sanity():
    """Pure-arithmetic check of the NAIVE prediction formula predicted_error(k) =
    (1 / (HUBBLE_DISTANCE * cs * k))^2 against DESIGN.md's own quoted numbers for cs = c/30, run
    BEFORE trusting any formula in this file. No simulation involved -- this just guards against a
    units/convention bug (e.g. HUBBLE_DISTANCE, or cs already being 1/HUBBLE_DISTANCE scaled)
    silently corrupting every other assertion below. This is the NAIVE (undamped) formula --
    DESIGN.md's own quoted numbers are reproduced by it exactly, confirming this project's units
    are right -- but it is NOT what test_ksplit uses for the actual functional-form comparison
    (see that function and the module docstring's "FIX" note for why the damping-corrected version
    is used there instead).
    """
    cs = CS_DESIGN_POINT
    for k, expected, rtol in [(0.01, 1.0, 0.05), (0.1, 1e-2, 0.05), (0.3, 1e-3, 0.15)]:
        predicted = (1.0 / (driver.HUBBLE_DISTANCE * cs * k)) ** 2
        assert onp.isclose(predicted, expected, rtol=rtol), (
            f"predicted_error formula gives {predicted} at k={k}, cs=c/30; expected ~{expected}. "
            f"Check units/conventions (HUBBLE_DISTANCE, cs) before trusting the rest of Gate B.")


def test_corrected_formula_reduces_to_naive_at_tau0():
    """Pure-arithmetic check that the CORRECTED formula ((gamma^2 + tau*gamma)/(cs k)^2, used by
    test_ksplit) reduces exactly to the naive formula checked above when tau=0 -- i.e. the fix only
    adds the damping term, it does not change anything else about the formula.
    """
    cs = CS_DESIGN_POINT
    gamma = 1.0 / driver.HUBBLE_DISTANCE
    for k in [0.01, 0.1, 0.3]:
        naive = (gamma / (cs * k)) ** 2
        corrected_tau0 = (gamma ** 2 + 0.0 * gamma) / (cs * k) ** 2
        assert onp.isclose(naive, corrected_tau0, rtol=1e-12)


@pytest.fixture(scope="module")
def gate_b_ics():
    """Build the shared 2LPT ICs / kernels / cosmology / linear reference field once, reused across
    the cs parametrization below (the cs scan only changes the hyperbolic solver's wave speed, not
    the ICs -- no need to rebuild the res=256 DiscoDJ pipeline three times).
    """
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

    # Reference field (DESIGN.md Gate B: "no simulation needed for the reference -- it's
    # P_ini(k) * (D(a=1)/D(a_ini))^2"). diagnostics.linearly_grown_field's own docstring says this
    # is "the exact linear-theory reference FIELD" (a real-space field, not a smooth theoretical
    # P(k) curve) -- so we build the actual density-contrast FIELD at a_ini for THIS realization
    # (CIC-depositing the very same 2LPT initial positions x0 that seed driver.run below, i.e. the
    # "realistic 2LPT initial conditions at linear amplitude"), then grow that field to a=1 with a
    # single scalar multiply (delta_lin(a) = delta_ini * D(a)/D(a_ini), exact in linear theory,
    # since every Fourier mode scales by the same D(a)). No time integration/simulation is used --
    # only one CIC deposit and one multiply, matching DESIGN.md's "no simulation" wording. Using
    # the SAME realization (rather than a smooth ensemble-average P(k)) also cancels most sample
    # variance in the T(k) = sqrt(P_hyp/P_lin) ratio below, since low-k modes are still essentially
    # unevolved and in-phase between the hyperbolic run and this reference at those scales.
    x0, _pi0 = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_ini = scatter(mesh0, x0, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
    growth_ratio = float(forcesplit.growth_D(cosmo, A_END) / forcesplit.growth_D(cosmo, A_INI))
    delta_lin_final = diagnostics.linearly_grown_field(delta_ini, growth_ratio)

    return {
        "cosmo": cosmo, "q": q, "grad_phi_ini": grad_phi_ini, "grad_inv_mu2": grad_inv_mu2,
        "n_part_tot": n_part_tot, "delta_lin_final": delta_lin_final, "growth_ratio": growth_ratio,
    }


@pytest.mark.parametrize("cs_label,cs", CS_SCAN)
def test_ksplit(gate_b_ics, cs_label, cs):
    cosmo = gate_b_ics["cosmo"]
    q = gate_b_ics["q"]
    grad_phi_ini = gate_b_ics["grad_phi_ini"]
    grad_inv_mu2 = gate_b_ics["grad_inv_mu2"]
    delta_lin_final = gate_b_ics["delta_lin_final"]
    n_part_tot = gate_b_ics["n_part_tot"]

    # Unsplit hyperbolic ablation (DESIGN.md Gate B): real 2LPT ICs (via grad_phi_ini/grad_inv_mu2,
    # used for x0/pi0 inside driver.run), but the FORCE/residual-density kernels are zeroed --
    # delta_res = delta_actual (no 2LPT subtraction) and the total force is pure hyperbolic
    # acceleration, with no analytic long-range term at all (driver.run's force_kernels docstring).
    zero_kernels = (jnp.zeros_like(grad_phi_ini), jnp.zeros_like(grad_inv_mu2))
    run_result = driver.run(
        cosmo=cosmo, q=q, grad_phi_ini=grad_phi_ini, grad_inv_mu2=grad_inv_mu2,
        boxsize=BOXSIZE, res_pm=RES_PM, a_ini=A_INI, a_end=A_END,
        n_bullfrog_steps=N_BULLFROG_STEPS, cs=cs, k_split=K_SPLIT_HINT, safety=0.9,
        dtype_num=64, worder=2, collect_all=False, force_kernels=zero_kernels,
    )
    pos_final = run_result["pos"]

    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_hyp = scatter(mesh0, pos_final, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)

    k, error, n_modes = diagnostics.fractional_growth_error(delta_hyp, delta_lin_final, BOXSIZE)

    # Smooth before extracting k_split (5-bin trailing running median): a SINGLE white-noise
    # realization has real per-bin shot noise (fewer independent modes per k-shell at low k, and
    # the signal itself shrinking toward the box's shot-noise floor at high k), which makes the raw
    # `error` array cross back and forth around any few-percent threshold rather than transitioning
    # cleanly once. find_k_split's descending-crossing definition assumes (and DESIGN.md's physics
    # predicts) a single clean transition; smoothing suppresses sampling noise without changing the
    # underlying trend used for the functional-form check above, which is done on the RAW error.
    def _trailing_median(x, w=5):
        return onp.array([onp.median(x[max(0, i - w + 1):i + 1]) for i in range(len(x))])

    error_smoothed = _trailing_median(onp.asarray(error))
    k_split_measured = diagnostics.find_k_split(k, error_smoothed, threshold=K_SPLIT_THRESHOLD)

    # Corrected prediction (see module docstring "FIX"): DESIGN.md's (H/(cs k))^2 is only the pure
    # wave (gamma^2) term of the damped driven oscillator's forced-response error; the damping term
    # tau*gamma, tau = 2*cs*k_split_hint (the SAME tau driver.run uses internally), must be added.
    gamma = 1.0 / driver.HUBBLE_DISTANCE  # H/c at a=1 (E(1)=1 for flat LCDM)
    tau = float(hyperbolic.critical_damping(cs, K_SPLIT_HINT))
    prefactor = gamma ** 2 + tau * gamma  # replaces the naive formula's bare gamma^2
    predicted_error = prefactor / (cs * k) ** 2

    # PASS condition 1: measured error tracks the predicted (corrected) form over roughly a decade
    # in k. The comparison window is chosen PER cs as [k where predicted=EPS_HI, k where
    # predicted=EPS_LO] rather than one fixed [0.01, 0.3] window for every cs, because the predicted
    # k_split (and with it the "leading-order regime" of the formula) itself scales as 1/cs: a fixed
    # window would sit deep in the nonlinear/retardation-saturated regime (error -> O(1), where the
    # quadratic-in-1/k form is not expected to hold) for the slow c/100 solver, and would dip below
    # the box fundamental mode for the fast c/10 solver. EPS_HI = 0.3 (not ~1) is deliberately below
    # saturation, to stay inside the formula's regime of validity; EPS_LO = 1e-3 matches DESIGN.md's
    # own quoted floor (for the NAIVE formula; used here only to anchor the window's scale, not as a
    # literal target for the corrected formula).
    #
    # Nyquist cap FIXED from 0.9*k_nyquist_pm to 0.25*k_nyquist_pm (see RESULTS.md "Gate B: root
    # cause confirmed" and the Gate E investigation it links): CIC/mesh aliasing (delta_hyp is built
    # by CIC-depositing real particles onto the res_pm mesh) makes measured/predicted rise smoothly
    # above 1 starting around k ~ 0.2-0.25 * k_nyquist_pm, the SAME signature found in the Gate E
    # follow-up (there, tracked to res_pm vs. particle-grid resolution mismatch, not a retardation
    # or BullFrog-weight effect). At 0.9*k_nyquist_pm the window swallowed this aliasing-contaminated
    # region wholesale, which is what made the ORIGINAL fix (damping term added, but this cap left
    # at 0.9) still show a large median deviation despite the corrected formula being verified
    # correct in the decoupled (no-BullFrog, no-CIC) field-only test.
    k_fundamental = 2.0 * onp.pi / BOXSIZE
    k_nyquist_pm = onp.pi * RES_PM / BOXSIZE
    k_lo = max(onp.sqrt(prefactor / (cs ** 2 * FUNCTIONAL_FORM_EPS_HI)), 2.0 * k_fundamental)
    k_hi = min(onp.sqrt(prefactor / (cs ** 2 * FUNCTIONAL_FORM_EPS_LO)), 0.25 * k_nyquist_pm)
    assert k_lo < k_hi, (
        f"cs={cs_label}: functional-form comparison window is empty ([{k_lo}, {k_hi}] h/Mpc) -- "
        f"widen RES_PM or revisit FUNCTIONAL_FORM_EPS_HI/LO for this cs.")

    mask = (k >= k_lo) & (k <= k_hi) & (n_modes > 0) & onp.isfinite(error)
    rel_dev = onp.abs(error[mask] / predicted_error[mask] - 1.0)
    # Median (not max) rel. deviation: a single noisy bin (few modes at the low-k end of the window)
    # should not fail an otherwise-good functional-form match; "within 20%" is read as the typical,
    # not every-single-bin-without-exception, agreement. Both are reported in the JSON regardless.
    median_rel_dev = float(onp.median(rel_dev)) if rel_dev.size else float("inf")
    max_rel_dev = float(onp.max(rel_dev)) if rel_dev.size else float("inf")
    functional_form_pass = bool(rel_dev.size > 0 and median_rel_dev < FUNCTIONAL_FORM_TOL)

    is_design_point = bool(onp.isclose(cs, CS_DESIGN_POINT))
    k_split_threshold_pass = bool(k_split_measured <= PASS_K_SPLIT_AT_DESIGN_POINT) if is_design_point else None
    kill_triggered = bool(is_design_point and k_split_measured > KILL_K_SPLIT)

    passed = functional_form_pass and (k_split_threshold_pass is not False)

    result_json = {
        "gate": "B", "cs_label": cs_label, "cs": cs, "k_split_hint": K_SPLIT_HINT,
        "res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE, "z_init": Z_INIT,
        "n_bullfrog_steps": N_BULLFROG_STEPS,
        "k": k.tolist(), "measured_error": error.tolist(), "measured_error_smoothed": error_smoothed.tolist(),
        "predicted_error": predicted_error.tolist(),
        "n_modes": n_modes.tolist(),
        "k_split_measured": float(k_split_measured),
        "functional_form_window_k": [float(k_lo), float(k_hi)],
        "functional_form_median_rel_dev": median_rel_dev,
        "functional_form_max_rel_dev": max_rel_dev,
        "functional_form_tol": FUNCTIONAL_FORM_TOL,
        "functional_form_pass": functional_form_pass,
        "is_design_point": is_design_point,
        "k_split_threshold_pass": k_split_threshold_pass,
        "kill_triggered": kill_triggered,
        "kill_message": (
            f"KILL CONDITION MET at cs=c/30: measured k_split={k_split_measured:.4f} h/Mpc > "
            f"{KILL_K_SPLIT} h/Mpc. Per DESIGN.md sec 6 & 8: the analytic long-range term would have "
            f"to cover essentially the whole resolved range, the residual channel would be empty, "
            f"and the hyperbolic-residual architecture is not viable -- STOP THE PROGRAM, do not "
            f"proceed to Gate C."
        ) if kill_triggered else None,
        "pass": bool(passed),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_label = cs_label.replace("/", "")  # "c/30" -> "c30" (filesystem-safe)
    with open(OUT_DIR / f"gate_b_{safe_label}.json", "w") as f:
        json.dump(result_json, f, indent=2)

    _measured_k_split[cs_label] = float(k_split_measured)
    _functional_form_pass[cs_label] = functional_form_pass

    assert not kill_triggered, result_json["kill_message"]
    assert functional_form_pass, (
        f"cs={cs_label}: measured growth error does not track the predicted (H/(cs k))^2 form "
        f"within {FUNCTIONAL_FORM_TOL:.0%} (median rel. dev. {median_rel_dev:.3f}, max "
        f"{max_rel_dev:.3f}) over k in [{k_lo:.4f}, {k_hi:.4f}] h/Mpc.")
    if is_design_point:
        assert k_split_threshold_pass, (
            f"cs=c/30: measured k_split={k_split_measured:.4f} h/Mpc exceeds the PASS threshold of "
            f"{PASS_K_SPLIT_AT_DESIGN_POINT} h/Mpc.")


def test_ksplit_scaling_summary():
    """PASS condition 3 (DESIGN.md Gate B): k_split scales as 1/cs across the scan, checked as
    k_split * cs being roughly constant across the three cs values (generous 40% tolerance,
    max/min ratio). Also re-reports the overall Gate B verdict (all three PASS conditions, plus the
    KILL check) in one summary JSON.

    Depends on test_ksplit having already populated _measured_k_split / _functional_form_pass for
    all three cs values -- see the module-level comment on those dicts for the execution-order
    assumption this relies on.
    """
    missing = [label for label, _ in CS_SCAN if label not in _measured_k_split]
    if missing:
        pytest.fail(
            f"test_ksplit did not populate k_split for {missing}; run the full parametrized "
            f"test_ksplit sweep before this summary test (e.g. `pytest tests/test_b_ksplit.py`).")

    cs_by_label = dict(CS_SCAN)
    products = {label: _measured_k_split[label] * cs_by_label[label] for label, _ in CS_SCAN}
    values = list(products.values())
    scaling_ratio = float(max(values) / min(values)) if min(values) > 0 else float("inf")
    scaling_pass = bool(scaling_ratio - 1.0 < SCALING_TOLERANCE)

    k_split_design_point = _measured_k_split["c/30"]
    k_split_threshold_pass = bool(k_split_design_point <= PASS_K_SPLIT_AT_DESIGN_POINT)
    kill_triggered = bool(k_split_design_point > KILL_K_SPLIT)
    all_functional_form_pass = bool(all(_functional_form_pass.values()))

    overall_pass = bool(
        all_functional_form_pass and scaling_pass and k_split_threshold_pass and not kill_triggered)

    summary = {
        "gate": "B", "n_bullfrog_steps": N_BULLFROG_STEPS, "res": RES, "res_pm": RES_PM,
        "boxsize": BOXSIZE, "z_init": Z_INIT, "k_split_hint": K_SPLIT_HINT,
        "cs_scan": [
            {"label": label, "cs": cs_by_label[label], "k_split_measured": _measured_k_split[label],
             "k_split_times_cs": products[label], "functional_form_pass": _functional_form_pass[label]}
            for label, _ in CS_SCAN
        ],
        "scaling_ratio_max_over_min": scaling_ratio,
        "scaling_tolerance": SCALING_TOLERANCE,
        "scaling_pass": scaling_pass,
        "all_functional_form_pass": all_functional_form_pass,
        "k_split_at_design_point": k_split_design_point,
        "pass_k_split_threshold_at_design_point": k_split_threshold_pass,
        "kill_triggered": kill_triggered,
        "kill_message": (
            f"KILL CONDITION MET: measured k_split={k_split_design_point:.4f} h/Mpc at cs=c/30 "
            f"exceeds the {KILL_K_SPLIT} h/Mpc kill threshold (DESIGN.md sec 6). Per DESIGN.md "
            f"sec 8: STOP THE PROGRAM -- do not proceed to Gate C."
        ) if kill_triggered else None,
        "pass": overall_pass,
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_b_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    assert not kill_triggered, summary["kill_message"]
    assert scaling_pass, (
        f"k_split does not scale as 1/cs across the scan: k_split*cs = {products}, ratio "
        f"max/min = {scaling_ratio:.3f} exceeds the generous tolerance of "
        f"{1 + SCALING_TOLERANCE:.2f}x.")
    assert k_split_threshold_pass, (
        f"k_split={k_split_design_point:.4f} h/Mpc at cs=c/30 exceeds the PASS threshold of "
        f"{PASS_K_SPLIT_AT_DESIGN_POINT} h/Mpc.")
    assert all_functional_form_pass, (
        f"functional-form PASS condition failed for at least one cs in the scan: "
        f"{_functional_form_pass}.")
