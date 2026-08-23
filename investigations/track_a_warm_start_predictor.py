"""MOVING_MESH_IMPLEMENTATION.md §6.1 -- warm-start predictors (H-12, H-13).

The brief's own translation for this project: "the predictor should let the substep budget per
BullFrog step be cut. The accuracy-vs-truncated-pass curve between 1x and 0.1x has never been
measured -- only the endpoints (3055 passes -> 2.4e-7; ~305 -> P_ratio dev 0.39). Sweep it, with
and without the growth-scaled predictor, and report the pass count at which E4-level accuracy is
retained."

Note on what "no predictor" means here: `driver.run_no_split`'s own field_subcycle ALREADY carries
`(phi, phi_prev)` across BullFrog steps unmodified -- i.e. predictor #1 ("recycling",
`phi_n^(0)=phi_{n-1}`) is already the project's existing default, not a new thing to add. The
genuinely untested lever is predictor #2, the GROWTH-SCALED rescale (H-13):
`phi_n^(0) = (D(a_n)/D(a_{n-1})) * phi_{n-1}`, applied to BOTH carries `(phi, phi_prev)` per the
brief's own instruction ("apply the predictor to both carries so the implied relaxation velocity
stays consistent").

Reference: the SAME matched-operator monolithic reference as Gate E4
(`tests/test_e4_no_split.py`), full CFL-required budget (3055 passes at res_pm=192/N_p=6) --
isolates "does truncating the substep budget hurt" from the separate, already-accepted
FD-vs-spectral-gradient systematic (which the matched-operator reference does not have).
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather
from discodj.core.grids import get_fourier_grid

from hyppm import driver, hyperbolic, kernelsplit, diagnostics, forcesplit

RESULTS_DIR = Path("/global/u1/c/cjacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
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
K_SCIENCE = 0.1

E4_TOL_R = 1e-4
E4_TOL_P = 1e-2


def _build_dj():
    dj = DiscoDJ(dim=3, res=RES, boxsize=BOXSIZE, cosmo=COSMO_KWARGS, precision="double")
    return (dj.with_timetables()
              .with_linear_ps(transfer_function="Eisenstein-Hu")
              .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
              .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))


def _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2):
    """Verbatim copy of test_e4_no_split.py's own reference builder (full-accuracy target)."""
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


def _run_truncated(cosmo, q, grad_phi_ini, grad_inv_mu2, budget_frac, growth_scaled):
    """run_no_split's own loop, with m_n truncated to budget_frac (deta held FIXED at the CFL-safe
    value, per the already-corrected §6.2 methodology -- never proportionally inflate deta).
    growth_scaled=True rescales BOTH (phi, phi_prev) by D(a_n)/D(a_{n-1}) at the START of each step,
    before that step's own truncated relaxation (H-13, applied to both carries per the brief)."""
    tau = float(hyperbolic.critical_damping(CS, K_F))
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    m_n_full, deta_n_full = driver.subcycle_counts(cosmo, schedule["all_a"], DX, CS, safety=0.9)
    m_n = [max(4, int(round(m * budget_frac))) for m in m_n_full]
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

    total_passes = int(sum(m_n))
    return onp.asarray(x.reshape(-1, 3)), total_passes, m_n


def _kresolved_vs_ref(pos, pos_ref, n_part_tot):
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, jnp.asarray(pos), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_ref = onp.asarray(scatter(mesh0, jnp.asarray(pos_ref), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))

    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta, delta_ref, BOXSIZE)
    k_t, p_s, nm_t = diagnostics.power_spectrum(delta, BOXSIZE)
    _, p_m, _ = diagnostics.power_spectrum(delta_ref, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_s / p_m

    def _agg(mask_r, mask_t):
        max_1mr = float(onp.max(1 - r_k[mask_r])) if onp.any(mask_r) else float("nan")
        max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1))) if onp.any(mask_t) else float("nan")
        return max_1mr, max_pdev

    mask_r_full = (nm_r > 0) & (k_r <= K_NYQ_RESPM)
    mask_t_full = (nm_t > 0) & (k_t <= K_NYQ_RESPM)
    mask_r_sci = (nm_r > 0) & (k_r <= K_SCIENCE)
    mask_t_sci = (nm_t > 0) & (k_t <= K_SCIENCE)

    r_full, p_full = _agg(mask_r_full, mask_t_full)
    r_sci, p_sci = _agg(mask_r_sci, mask_t_sci)
    return dict(max_1mr_full=r_full, max_pdev_full=p_full, max_1mr_sci=r_sci, max_pdev_sci=p_sci)


def main(budget_fracs=(1.0, 0.5, 0.3, 0.2, 0.15, 0.1)):
    dj = _build_dj()
    cosmo = dj.cosmo
    q = jnp.asarray(dj.q).reshape(-1, 3)
    grad_phi_ini, grad_inv_mu2 = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini = jnp.asarray(grad_phi_ini).reshape(-1, 3)
    grad_inv_mu2 = jnp.asarray(grad_inv_mu2).reshape(-1, 3)
    n_part_tot = q.shape[0]

    print("=== building matched-operator monolithic reference (full budget) ===", flush=True)
    t0 = time.time()
    pos_ref = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)
    print(f"  done, {time.time()-t0:.1f}s", flush=True)

    rows = []
    for bf in budget_fracs:
        for growth_scaled in (False, True):
            label = "growth-scaled" if growth_scaled else "recycling-only (default)"
            t0 = time.time()
            pos, total_passes, m_n = _run_truncated(cosmo, q, grad_phi_ini, grad_inv_mu2, bf, growth_scaled)
            dt = time.time() - t0
            diag = _kresolved_vs_ref(pos, pos_ref, n_part_tot)
            row = dict(budget_frac=bf, growth_scaled=growth_scaled, total_passes=total_passes,
                      m_n=m_n, wall_s=dt, **diag)
            rows.append(row)
            print(f"budget_frac={bf:<5} {label:26s} passes={total_passes:5d} "
                 f"max(1-r) k<=kNyq/2={diag['max_1mr_full']:.3e} k<0.1={diag['max_1mr_sci']:.3e}  "
                 f"max|Pdev| k<=kNyq/2={diag['max_pdev_full']:.3e} k<0.1={diag['max_pdev_sci']:.3e}  "
                 f"({dt:.1f}s)", flush=True)

    with open(RESULTS_DIR / "track_a_warm_start_predictor.json", "w") as f:
        json.dump(dict(budget_fracs=list(budget_fracs), rows=rows,
                       e4_tol_r=E4_TOL_R, e4_tol_p=E4_TOL_P), f, indent=2)
    print("\nDONE", flush=True)
    return rows


if __name__ == "__main__":
    main()
