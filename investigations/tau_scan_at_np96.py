"""tau scan at fixed N_p=96 (RESULTS.md, "sixteenth session" follow-up): the N_p scan found
accuracy DEGRADES monotonically as N_p increases toward genuine propagation (cs*eta_step << L_box)
-- at N_p=96, max(1-r)=9.6e-3, max|Pdev|=0.19, far worse than N_p=6's 2.4e-7/7e-4. Is this a real,
physical retardation effect (the scheme genuinely departing from instantaneous/Newtonian gravity
once it can't relax within a step), or a TUNING issue -- tau=2*c*k_F gives a damping decay length
2/tau=159 h^-1 Mpc, which does NOT fully decay within an 86 h^-1 Mpc step at N_p=96 (the user's own
flagged concern), so the frozen-source transient from each step's own warm start may not be fully
settled by the time BullFrog's kick reads off the force. Scan tau at N_p=96 to see whether
stronger damping (scaled to the SHORTER per-step domain, not the box-fundamental k_F) recovers
E4's baseline accuracy -- if it does, the N_p=96 degradation was a tuning issue, not a fundamental
retardation effect; if it doesn't, the degradation reflects genuine physics/discretization that
tau cannot fix.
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
N_P = 96
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE

# tau candidates: baseline (2*c*k_F, the box-fundamental choice), then progressively stronger
# damping scaled to the N_p=96 step's own (much shorter) typical domain -- eta_step ranges
# 58-278 h^-1 Mpc at N_p=96 (measured in np_tau_scan.py), so k_step ~ 2*pi/eta_step ~ 0.023-0.108
TAU_BASELINE = hyperbolic.critical_damping(CS, K_F)
TAU_LIST = [
    ("baseline (2c*k_F)", TAU_BASELINE),
    ("2c*k_(1/278)", hyperbolic.critical_damping(CS, 2 * onp.pi / 278.0)),
    ("2c*k_(1/86)", hyperbolic.critical_damping(CS, 2 * onp.pi / 86.0)),
    ("2c*k_(1/58)", hyperbolic.critical_damping(CS, 2 * onp.pi / 58.0)),
    ("4x baseline", 4 * TAU_BASELINE),
    ("16x baseline", 16 * TAU_BASELINE),
]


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

    pos_mono = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2, N_P)

    results = []
    for label, tau in TAU_LIST:
        out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                  A_INI, A_END, N_P, cs=CS, tau=tau, check_momentum=False)
        pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
        max_1mr, max_pdev = compare(pos, pos_mono, n_part_tot)
        row = {"label": label, "tau": tau, "decay_length_2_over_tau": 2.0 / tau,
              "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev}
        results.append(row)
        print(f"{label:20s}  tau={tau:.5f}  2/tau={2.0/tau:7.2f}  1-r={max_1mr:.3e}  Pdev={max_pdev:.3e}")

    with open(RESULTS_DIR / "tau_scan_at_np96.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "cs": CS, "n_p": N_P}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
