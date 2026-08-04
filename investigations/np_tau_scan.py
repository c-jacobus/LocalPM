"""N_p scan at FIXED total substeps (RESULTS.md, "sixteenth session" -- the decisive test the user
asked to run FIRST, since it determines which regime `run_no_split` is actually being validated in,
which determines how the buffer-width non-periodicity test should be interpreted).

N_p in {6, 24, 96}, each using the STANDARD CFL-derived `subcycle_counts` (so deta stays at the
CFL-stable bound throughout -- no artificial instability, unlike the fifteenth session's N_sub
scan). Total substeps stays invariant (~3055-3059, verified directly) regardless of N_p, since
that's set by eta_total/deta_max_cfl, not by how eta_total is sliced into BullFrog steps. What
changes is the PER-STEP domain of dependence: at N_p=6, cs*eta_step ranges ~930-2618 h^-1 Mpc
(relaxed regime, field crosses the box many times per step); at N_p=96, cs*eta_step ranges much
smaller (~57-279 h^-1 Mpc per this config's own schedule) -- genuine propagation, not full
relaxation, for at least the shorter steps.

Same E3/E4 methodology: compare against a monolithic reference sharing the exact same discrete
operators (lambda_disc, D1_symbol), at each N_p, tau=2*c*k_F (Gate E4's own default, held fixed
here -- a separate tau variation is a follow-up, not run in this pass given time).
"""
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

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RES = 256
RES_PM = 192
BOXSIZE = 1000.0
Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
N_P_LIST = [6, 24, 96]


def _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, n_p):
    dtype = jnp.float64
    n_part_tot = q.shape[0]
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    shape = (RES_PM,) * 3
    k_vecs = get_fourier_grid(shape, boxsize=BOXSIZE, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=64, with_jax=True)["k_vecs"]
    lam = kernelsplit.lambda_disc(k_vecs, DX)
    G_hat_disc = jnp.where(jnp.abs(lam) > 1e-300, 1.0 / lam, 0.0)

    for n in range(n_p):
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


def compare(pos_a, pos_b, n_part_tot):
    mesh0 = jnp.zeros((RES,) * 3, dtype=jnp.float64)
    delta_a = onp.asarray(scatter(mesh0, jnp.asarray(pos_a), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    delta_b = onp.asarray(scatter(mesh0, jnp.asarray(pos_b), n_part_tot, RES, BOXSIZE, dtype_num=64, worder=2))
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_a, delta_b, BOXSIZE)
    k_t, p_s, nm_t = diagnostics.power_spectrum(delta_a, BOXSIZE)
    _, p_m, _ = diagnostics.power_spectrum(delta_b, BOXSIZE)
    with onp.errstate(divide="ignore", invalid="ignore"):
        t_k = p_s / p_m
    mask_r = (nm_r > 0) & (k_r <= K_NYQ_RESPM)
    mask_t = (nm_t > 0) & (k_t <= K_NYQ_RESPM)
    max_1mr = float(onp.max(1 - r_k[mask_r]))
    max_pdev = float(onp.max(onp.abs(t_k[mask_t] - 1)))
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

    print(f"tau = {TAU:.5f}, cs={CS}, k_F={K_F:.5f}, 2/tau = {2.0/TAU:.2f} h^-1 Mpc (damping decay length)")

    results = []
    for n_p in N_P_LIST:
        schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, n_p, dtype_num=64)
        m_n, deta_n = driver.subcycle_counts(cosmo, schedule["all_a"], DX, CS, safety=0.9)
        eta_step = onp.asarray(m_n) * onp.asarray(deta_n)
        print(f"\nN_p={n_p}: total_substeps={sum(m_n)}, m_n=[{min(m_n)},{max(m_n)}], "
              f"cs*eta_step range=[{eta_step.min():.2f},{eta_step.max():.2f}] h^-1 Mpc "
              f"(box={BOXSIZE:.0f}, relaxed if >> box, propagating if << box)")

        pos_mono = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, n_p)
        out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                  A_INI, A_END, n_p, cs=CS, tau=TAU, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        max_1mr, max_pdev = compare(pos, pos_mono, n_part_tot)

        row = {"n_p": n_p, "total_substeps": int(sum(m_n)), "m_n_min": int(min(m_n)), "m_n_max": int(max(m_n)),
              "eta_step_min": float(eta_step.min()), "eta_step_max": float(eta_step.max()),
              "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev}
        results.append(row)
        print(f"N_p={n_p}: max(1-r(k))={max_1mr:.3e}, max|P_ratio-1|={max_pdev:.3e}")

    with open(RESULTS_DIR / "np_tau_scan.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "cs": CS, "tau": TAU}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
