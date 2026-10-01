"""Gate E follow-up diagnostic: replace the hyperbolic residual force's LOCAL 2nd-order central
difference gradient with a SPECTRAL 4th-order gradient (matching DISCO-DJ's own reference force,
which uses grad_kernel_order=4), via a monkey-patch of hyppm.forcesplit.hyperbolic_acceleration.

Motivation: Gate E's measured T(k)=P_ours/P_FFT rises smoothly and monotonically from ~1.0 at low
k to >7x near Nyquist, while r(k) stays >0.9999 throughout. Since both density fields are built
with an IDENTICAL final CIC deposit, the excess must originate in how particles got to their
positions during the run -- specifically a candidate is the mismatch between hyppm's local,
real-space, 2nd-order-accurate gradient (operators.gradient, used deliberately to keep the
residual force strictly local, DESIGN.md sec 0/1) and DISCO-DJ's reference force, which uses a
4th-order-accurate SPECTRAL finite-difference gradient kernel (less deviation from the true `ik`
response, especially near Nyquist). This diagnostic tests that specific hypothesis in isolation:
if it explains most of the T(k) excess, using the SAME order-4 spectral kernel here (even though
it's not local -- this is diagnostic only, not a proposed production change, which would violate
DESIGN.md's locality requirement) should make T(k) collapse back toward 1.

THIS IS A DIAGNOSTIC, NOT A PROPOSED CODE CHANGE: hyppm.forcesplit.hyperbolic_acceleration itself
is not modified on disk; this script monkey-patches the module attribute in its own process only.

Original Gate E docstring follows for context:

Gate E -- field-level accuracy (DESIGN.md sec 6).

Full split-force BullFrog run to z = 0 (a_end = 1) at the fiducial N = 256,
L_box = 1000 h^-1 Mpc, res_pm ~ 130, N_p = 6 (DISCO-DJ's quoted operating
point -- DESIGN.md sec 5 lists N_p in {6, 10, 20} for the gate ladder in
general, but the task/gate text singles out 6 here and gives no reason to
scan the others, so we don't), c_s = c/30 (= 1/30 in these units, c = 1).

hyppm.driver.run is used in its normal SPLIT production mode (force_kernels
left at its default None -- analytic 2LPT long-range + hyperbolic residual,
no ablation). It is compared against DISCO-DJ's own reference: an *unsplit*
FFT-force BullFrog run (`dj.run_nbody(stepper="bullfrog", method="pm", ...)`)
at the SAME a_ini/a_end/N_p -- i.e. the same DKDPiIntegrator.bullfrog()
schedule (alpha/beta weights, D-grid), started from the SAME white-noise
realization and the SAME order-2 exact-growth 2LPT initial conditions (both
methods read their ICs from the same `dj._lpt` object), so the only thing
that differs between the two final particle sets is how the gravitational
force was computed at each step: hyppm's local split solve vs. DISCO-DJ's
global FFT Poisson solve.

Both methods' final particle positions are CIC-deposited onto a common mesh
to build delta_ours / delta_fft, and compared with
hyppm.diagnostics.cross_correlation_coefficient (r(k), the phase-accuracy
diagnostic DESIGN.md is emphatic about -- P(k) agreement alone says nothing
about phase accuracy, which is what field-level inference depends on, so we
report r(k) explicitly rather than only P(k)/T(k)) and a direct power-ratio
P/P_FFT built from two hyppm.diagnostics.power_spectrum calls.

Note: DESIGN.md sec 6 Gate E literally specifies "transfer function `P/P_FFT`
within 1%" -- the plain ratio of power spectra. This is NOT the same
quantity as hyppm.diagnostics.transfer_function(), which computes
sqrt(P/P_ref) (correct for Gate B's own definition, T(k) = sqrt(P_hyp/P_lin),
DESIGN.md sec 6 Gate B). Using sqrt(P/P_FFT) here would silently halve the
effective tolerance on the power ratio (|sqrt(ratio)-1| < 0.01 allows the
ratio itself to deviate by ~2%, not 1%), so Gate E computes the ratio
directly instead of reusing that helper.

Mesh-resolution choice: the task text allows either res_pm or the
particle-grid resolution as the "common mesh", as long as it's used
consistently for both. We use res_pm (~130, the hyperbolic solver's own
field-mesh resolution, DESIGN.md sec 5) for THREE things: (1) hyppm's own
res_pm argument (fixed by the fiducial config, no choice there), (2)
DISCO-DJ's own internal PM force resolution in run_nbody, and (3) the final
comparison mesh. Using the same value for (2) means the two runs differ only
in *how* gravity is solved on a given force-mesh resolution (split
analytic+local-hyperbolic vs. global FFT), not conflated with a force-mesh
resolution mismatch -- the cleaner test of the actual claim under test.
k_Nyquist is then defined on that same mesh, pi * res_pm / boxsize, per the
gate text ("using the field-mesh resolution since that's the common
comparison mesh").

k_split: reusing Gate B's analytic estimate rather than re-measuring it here
(gate text: "do not duplicate a full Gate-B run"). Gate B's predicted
fractional growth error is (1/(HUBBLE_DISTANCE * cs * k))**2 (DESIGN.md sec
6: predicted error ~ (H/(cs k))^2 with H the conformal Hubble rate, here
approximated at the HUBBLE_DISTANCE = c/H0 scale used throughout hyppm's
time bookkeeping); k_split is defined as the k where this crosses 1%
(=0.01). Inverting:
    k_split = 1 / (HUBBLE_DISTANCE * cs * sqrt(0.01))
which gives ~0.1 h/Mpc at cs = c/30, consistent with DESIGN.md's "k_split <=
0.15 h/Mpc" Gate B bound at this cs. This is an ANALYTIC ESTIMATE used only
to (a) set this run's critical damping tau = 2*cs*k_split and (b) split the
k-axis for the pass/fail conditions below -- it is not a re-measurement.

PASS (DESIGN.md sec 6, Gate E):
  1. 1 - r(k) < 1e-3 for all k < k_split.
  2. 1 - r(k) < 1e-2 at k = k_Nyquist / 2.
  3. |P/P_FFT - 1| < 0.01 (transfer function within 1%) for all k < k_split.
"""
import json
import os
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid
from discodj.core.kernels import gradient_kernel

from hyppm import driver, forcesplit, diagnostics

OUT_DIR = Path(os.environ.get("HYPPM_OUT", "."))


def hyperbolic_acceleration_spectral_order4(phi_res, pos, dx, boxsize, res_pm, dtype_num=64, worder=2):
    """Diagnostic-only replacement for forcesplit.hyperbolic_acceleration: SPECTRAL 4th-order
    gradient (matching DISCO-DJ's grad_kernel_order=4) instead of operators.gradient's local
    2nd-order central difference. See module docstring.
    """
    dim = phi_res.ndim
    n_part_tot = pos.shape[0]
    k_vecs = get_fourier_grid((res_pm,) * dim, boxsize=boxsize, sparse_k_vecs=True, full=False,
                             relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = jnp.fft.rfftn(phi_res)
    acc_grid = []
    for ax in range(dim):
        grad_k = gradient_kernel(k_vecs, axis=ax, order=4, with_jax=True)
        acc_grid.append(-jnp.fft.irfftn(grad_k * fphi, s=phi_res.shape))
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res_pm, boxsize=boxsize,
               dtype_num=dtype_num, worder=worder)
        for ax in range(dim)
    ], axis=-1)


# Monkey-patch: forcesplit.total_acceleration looks up hyperbolic_acceleration via forcesplit's
# own module globals at call time, so this affects driver.run (which imported total_acceleration
# by reference) without editing forcesplit.py on disk.
forcesplit.hyperbolic_acceleration = hyperbolic_acceleration_spectral_order4

# --- Fiducial gate config (DESIGN.md sec 5, sec 6 "Gate E") ---
RES = 256                          # particle grid resolution (N = 256^3 particles)
RES_PM = 130                       # field-mesh resolution (N_phi ~ 130); also used as the common
                                   # CIC mesh and as DISCO-DJ's own internal PM force resolution
                                   # (see module docstring for why)
BOXSIZE = 1000.0                  # h^-1 Mpc
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6                           # DISCO-DJ's quoted operating point (DESIGN.md sec 5)
CS = 1.0 / 30.0                   # design point c_s = c/30, c = 1 in these units
SEED = 0

COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

# Analytic k_split estimate, reused from Gate B rather than re-measured (see module docstring).
K_SPLIT_PREDICTED = 1.0 / (driver.HUBBLE_DISTANCE * CS * onp.sqrt(0.01))

# Standard definition, evaluated on the common comparison mesh (res_pm).
K_NYQUIST = onp.pi * RES_PM / BOXSIZE
K_HALF_NYQUIST = K_NYQUIST / 2.0


def _build_dj():
    """DiscoDJ pipeline: linear ICs (Eisenstein-Hu) -> white noise -> 2LPT (exact growth).

    Both the hyppm run and DISCO-DJ's own reference run below read their initial conditions
    from this SAME `dj` object (same white-noise realization, same order-2 exact-growth LPT
    kernels), so the two final particle sets differ only in how the force was computed.
    """
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    return dj


def _nearest_valid(k, n_modes, target):
    """Index of the populated (n_modes > 0) bin whose mean k is closest to `target`."""
    valid_idx = onp.flatnonzero(n_modes > 0)
    return int(valid_idx[onp.argmin(onp.abs(k[valid_idx] - target))])


def test_field_level_accuracy_gradorder4():
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    # --- hyppm split-force BullFrog: production path, normal SPLIT mode (force_kernels=None) ---
    out_ours = driver.run(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                          CS, k_split=K_SPLIT_PREDICTED, safety=0.9, dtype_num=64, worder=2)
    pos_ours = jnp.asarray(out_ours["pos"]).reshape(-1, 3)

    # --- DISCO-DJ's own reference: unsplit FFT BullFrog at matched N_p (same a_ini/a_end/N_p
    # schedule, same ICs -- see _build_dj docstring) ---
    X_final, P_final, a_final = dj.run_nbody(
        a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog", method="pm",
        res_pm=RES_PM, antialias=0, grad_kernel_order=4, laplace_kernel_order=0, worder=2,
        deconvolve=False, nlpt_order_ics=2, exact_growth=True, convert_to_numpy=False)
    pos_fft = jnp.asarray(X_final).reshape(-1, 3)

    # --- Build final CIC density on the common mesh (res_pm) for both methods ---
    mesh0 = jnp.zeros((RES_PM,) * 3, dtype=jnp.float64)
    delta_ours = onp.asarray(scatter(mesh0, pos_ours, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2))
    delta_fft = onp.asarray(scatter(mesh0, pos_fft, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, n_modes_r = diagnostics.cross_correlation_coefficient(delta_ours, delta_fft, BOXSIZE)

    # Literal DESIGN.md quantity: P/P_FFT (plain power ratio), NOT
    # diagnostics.transfer_function's sqrt(P/P_ref) -- see module docstring.
    k_t, p_ours, n_modes_t = diagnostics.power_spectrum(delta_ours, BOXSIZE)
    _, p_fft, _ = diagnostics.power_spectrum(delta_fft, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_ours / p_fft

    # --- Pass condition 1: 1 - r(k) < 1e-3 for all k < k_split ---
    low_k_r = (n_modes_r > 0) & (k_r < K_SPLIT_PREDICTED)
    one_minus_r_low_k = 1.0 - r_k[low_k_r]
    max_one_minus_r_low_k = float(onp.max(one_minus_r_low_k)) if onp.any(low_k_r) else float("nan")
    cond1 = bool(onp.any(low_k_r)) and bool(onp.all(one_minus_r_low_k < 1e-3))

    # --- Pass condition 2: 1 - r(k) < 1e-2 at k = k_Nyquist / 2 (nearest populated bin) ---
    idx_half_nyq = _nearest_valid(k_r, n_modes_r, K_HALF_NYQUIST)
    k_at_half_nyq = float(k_r[idx_half_nyq])
    r_at_half_nyq = float(r_k[idx_half_nyq])
    one_minus_r_half_nyq = 1.0 - r_at_half_nyq
    cond2 = one_minus_r_half_nyq < 1e-2

    # --- Pass condition 3: |P/P_FFT - 1| < 0.01 for all k < k_split (literal ratio, not sqrt) ---
    low_k_t = (n_modes_t > 0) & (k_t < K_SPLIT_PREDICTED)
    t_dev_low_k = onp.abs(t_k[low_k_t] - 1.0)
    max_t_dev_low_k = float(onp.max(t_dev_low_k)) if onp.any(low_k_t) else float("nan")
    cond3 = bool(onp.any(low_k_t)) and bool(onp.all(t_dev_low_k < 0.01))

    passed = cond1 and cond2 and cond3

    result = {
        "gate": "E",
        "res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE,
        "z_init": Z_INIT, "a_ini": A_INI, "a_end": A_END, "n_p": N_P, "cs": CS,
        "k_split_predicted": float(K_SPLIT_PREDICTED),
        "k_nyquist": float(K_NYQUIST), "k_half_nyquist": float(K_HALF_NYQUIST),
        "k_r": k_r.tolist(), "r_k": r_k.tolist(), "n_modes_r": n_modes_r.tolist(),
        "k_t": k_t.tolist(), "t_k": t_k.tolist(), "n_modes_t": n_modes_t.tolist(),
        "max_one_minus_r_low_k": max_one_minus_r_low_k,
        "k_at_half_nyquist_bin": k_at_half_nyq,
        "r_at_half_nyquist": r_at_half_nyq,
        "one_minus_r_at_half_nyquist": one_minus_r_half_nyq,
        "max_abs_transfer_dev_low_k": max_t_dev_low_k,
        "cond1_r_low_k_pass": cond1,
        "cond2_r_half_nyquist_pass": cond2,
        "cond3_transfer_low_k_pass": cond3,
        "pass": bool(passed),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results")
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "gate_e_gradorder4.json", "w") as f:
        json.dump(result, f, indent=2)
    with open(RESULTS_DIR / "gate_e_gradorder4.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"cond1 (1-r(k)<1e-3, k<k_split): {cond1}  (max 1-r(k) in range = {max_one_minus_r_low_k})")
    print(f"cond2 (1-r(k)<1e-2 @ k_Nyq/2):  {cond2}  (1-r(k) = {one_minus_r_half_nyq} at k={k_at_half_nyq})")
    print(f"cond3 (|P/P_FFT-1|<0.01, k<k_split): {cond3}  (max dev = {max_t_dev_low_k})")
    print(f"overall pass: {passed}")


if __name__ == "__main__":
    test_field_level_accuracy_gradorder4()
