"""Does the multigrid V-cycle (`multigrid_hyperbolic.run_multigrid`) recover accuracy that a
plain, EQUALLY-TRUNCATED single-level relaxation (`driver.run_no_split` with `n_sub_override`)
loses, at the SAME reduced total fine-level pass budget -- the actual multigrid speedup thesis,
tested directly rather than assumed? Reference is the matched-operator monolithic FFT solve (same
methodology as Gate E4 / `tests/test_e4_no_split.py`), which shares `run_no_split`'s own discrete
operators exactly, isolating "does this time-stepper reach the right elliptic solution" from the
separate FD-vs-spectral discretization systematic every local-gradient PM code in this project
already carries (that systematic is orthogonal to this question and would be present identically
in all three variants compared here, so it does not confound the comparison).

Also reports directly against DISCO-DJ's own spectral-gradient reference (mirroring
`e4_vs_spectral.py`), per the user's explicit request to test the multigrid infrastructure against
DISCO-DJ, not only against this project's own internal matched-operator reference.
"""
import time
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, forcesplit, hyperbolic, diagnostics, kernelsplit
from multigrid_hyperbolic import run_multigrid

RES = 128
RES_PM = 96
BOXSIZE = 500.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Multigrid config
FACTOR = 4
HALF_WIDTH = 8
K_FINE = 5
K_COARSE = 10
N_VCYCLES = 10   # total fine passes per BullFrog step = K_FINE * N_VCYCLES = 50


def _monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2):
    """Exact elliptic solve every step, sharing run_no_split's own discrete operators exactly --
    the "perfect field solver" ceiling for THIS architecture's own operator choice, mirroring Gate
    E4's own reference construction."""
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = kernelsplit.lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)

    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, RES_PM, BOXSIZE, dtype_num=64, worder=2)
        fdelta = jnp.fft.rfftn(delta_actual)
        fphi = G_hat_disc * fdelta
        grid = [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, DX) * fphi, s=shape) for kv in k_vecs]
        A_mid = jnp.stack([gather(grid[ax], x_mid, n_part_tot=n_part_tot, res=RES_PM, boxsize=BOXSIZE,
                                  dtype_num=64, worder=2) for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
    return onp.asarray(x.reshape(-1, 3))


def _kresolved(pos_a, pos_b, n_part_tot, label):
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_a = onp.asarray(scatter(mesh0, jnp.asarray(pos_a), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_b = onp.asarray(scatter(mesh0, jnp.asarray(pos_b), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_a, delta_b, BOXSIZE)
    k_t, p_a, nm_t = diagnostics.power_spectrum(delta_a, BOXSIZE)
    _, p_b, _ = diagnostics.power_spectrum(delta_b, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_a / p_b
    mask_r = (nm_r > 0) & (k_r <= 0.5 * K_NYQ_RESPM)
    mask_t = (nm_t > 0) & (k_t <= 0.5 * K_NYQ_RESPM)
    max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
    print(f"[{label}] k<=k_Nyq/2: max(1-r(k))={max_1mr:.4e}  max|P_ratio-1|={max_pdev:.4e}")
    return max_1mr, max_pdev


def main():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    tau = float(hyperbolic.critical_damping(CS, K_F))

    m_n, _ = driver.subcycle_counts(cosmo, driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P)["all_a"],
                                    DX, CS, safety=0.9)
    full_budget_total = sum(m_n)
    reduced_budget_per_step = K_FINE * N_VCYCLES
    print(f"config: RES={RES} RES_PM={RES_PM} BOXSIZE={BOXSIZE} N_P={N_P}, dx={DX:.4f}")
    print(f"full CFL substep counts per step: {m_n} (total={full_budget_total})")
    print(f"reduced budget per step (multigrid fine passes AND truncated-baseline substeps): "
         f"{reduced_budget_per_step} ({full_budget_total / (reduced_budget_per_step * N_P):.1f}x fewer "
         f"fine-mesh passes overall vs the full run_no_split budget)")

    print("\n--- (0) matched-operator monolithic reference (exact elliptic solve every step) ---")
    pos_mono = _monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    print("\n--- (1) run_no_split, FULL CFL substep budget (this project's own current baseline) ---")
    t0 = time.time()
    out_full = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                   A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False)
    jax.block_until_ready(out_full["pos"])
    t_full = time.time() - t0
    pos_full = onp.asarray(jnp.asarray(out_full["pos"]).reshape(-1, 3))
    print(f"  wall time: {t_full:.2f}s, total fine passes: {full_budget_total}")

    print("\n--- (2) FAIR truncated baseline: SAME fixed CFL-safe deta_fine as run_multigrid, "
         "SAME 50 fine passes/step, k_coarse=0 (NO coarse correction) -- via run_multigrid itself "
         "with k_coarse=0, which Test 1 in multigrid_hyperbolic.py already verified degenerates "
         "EXACTLY to plain field_subcycle. NOT driver.run_no_split's own n_sub_override, which "
         "instead ENLARGES deta to cover the same elapsed time with fewer substeps -- that pushes "
         "past the CFL bound and is unconditionally unstable (confirmed: it produced NaN when "
         "tried), a known, already-documented failure mode (CLAUDE.md, sixteenth session), not a "
         "fair comparison for isolating what the coarse correction itself buys. ---")
    t0 = time.time()
    out_trunc = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                              cs=CS, tau_fine=tau, tau_coarse=tau, factor=FACTOR, half_width=HALF_WIDTH,
                              k_fine=reduced_budget_per_step, k_coarse=0, n_vcycles_per_step=1,
                              check_momentum=False)
    jax.block_until_ready(out_trunc["pos"])
    t_trunc = time.time() - t0
    pos_trunc = onp.asarray(jnp.asarray(out_trunc["pos"]).reshape(-1, 3))
    print(f"  wall time: {t_trunc:.2f}s, total fine passes: {reduced_budget_per_step * N_P}")

    print(f"\n--- (3) run_multigrid, SAME reduced fine-pass budget + coarse correction "
         f"(factor={FACTOR}, k_fine={K_FINE}, k_coarse={K_COARSE}, n_vcycles={N_VCYCLES}) ---")
    t0 = time.time()
    out_mg = run_multigrid(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM, A_INI, A_END, N_P,
                           cs=CS, tau_fine=tau, tau_coarse=tau, factor=FACTOR, half_width=HALF_WIDTH,
                           k_fine=K_FINE, k_coarse=K_COARSE, n_vcycles_per_step=N_VCYCLES, check_momentum=False)
    jax.block_until_ready(out_mg["pos"])
    t_mg = time.time() - t0
    pos_mg = onp.asarray(jnp.asarray(out_mg["pos"]).reshape(-1, 3))
    coarse_cells_frac = (1.0 / FACTOR) ** 3
    fine_equiv_total = N_P * N_VCYCLES * (K_FINE + K_COARSE * coarse_cells_frac)
    print(f"  wall time: {t_mg:.2f}s, total fine passes: {reduced_budget_per_step * N_P}, "
         f"+coarse passes: {N_P * N_VCYCLES * K_COARSE} (each {coarse_cells_frac:.4f}x the cost of a "
         f"fine pass) -> fine-equivalent total ~= {fine_equiv_total:.1f}")

    print("\n=== k-resolved accuracy, each variant vs the matched-operator monolithic reference ===")
    r1 = _kresolved(pos_full, pos_mono, n_part_tot, "(1) run_no_split FULL budget")
    r2 = _kresolved(pos_trunc, pos_mono, n_part_tot, "(2) run_no_split TRUNCATED, no correction")
    r3 = _kresolved(pos_mg, pos_mono, n_part_tot, "(3) run_multigrid, SAME truncated budget")

    print("\n=== vs DISCO-DJ's own spectral-gradient reference (grad_kernel_order=4) ===")
    X_spec, _, _ = dj.run_nbody(a_ini=A_INI, a_end=A_END, n_steps=N_P, time_var="D", stepper="bullfrog",
                                method="pm", res_pm=RES_PM, antialias=0, grad_kernel_order=4,
                                laplace_kernel_order=0, worder=2, deconvolve=False, nlpt_order_ics=2,
                                exact_growth=True, convert_to_numpy=False)
    pos_spec = jnp.asarray(X_spec).reshape(-1, 3)
    r1s = _kresolved(pos_full, pos_spec, n_part_tot, "(1) run_no_split FULL budget vs DISCO-DJ")
    r2s = _kresolved(pos_trunc, pos_spec, n_part_tot, "(2) run_no_split TRUNCATED vs DISCO-DJ")
    r3s = _kresolved(pos_mg, pos_spec, n_part_tot, "(3) run_multigrid vs DISCO-DJ")

    result = {
        "config": {"res": RES, "res_pm": RES_PM, "boxsize": BOXSIZE, "n_p": N_P,
                  "full_budget_total": full_budget_total, "reduced_budget_per_step": reduced_budget_per_step,
                  "factor": FACTOR, "half_width": HALF_WIDTH, "k_fine": K_FINE, "k_coarse": K_COARSE,
                  "n_vcycles": N_VCYCLES},
        "wall_time_s": {"full": t_full, "truncated": t_trunc, "multigrid": t_mg},
        "vs_monolithic": {"full": r1, "truncated": r2, "multigrid": r3},
        "vs_discodj_spectral": {"full": r1s, "truncated": r2s, "multigrid": r3s},
    }
    with open(RESULTS_DIR / "multigrid_vs_reference.json", "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nsaved -> {RESULTS_DIR / 'multigrid_vs_reference.json'}")


if __name__ == "__main__":
    main()
