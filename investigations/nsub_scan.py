"""N_sub scan (RESULTS.md, "fifteenth session" -- the decisive experiment): does `run_no_split`
still track the true dynamics with FAR FEWER substeps per BullFrog step than the CFL-derived
count (~509 at the fiducial config)? Gate E4's own validated config relaxes phi fully to the
elliptic solution every step (cs*N_sub*deta = cs*eta_BullFrogStep ~1377 h^-1 Mpc, larger than the
1000 h^-1 Mpc box -- so E4 is comparing an elliptic solve against an elliptic solve, not testing
retarded-gravity propagation at all). If a MUCH smaller N_sub still passes E4's own accuracy bar
(warm-started from the previous step's phi, tracking only the CHANGE in the source rather than
fully re-relaxing), the implied ghost width `cs*N_sub*deta` is the number that decides whether
"Claim B" (memory retirement / domain decomposition over cosmological durations at cs=c) is viable
at all, or whether it strictly requires cs<<c (i.e. the split that was just superseded).

Same E3/E4 methodology: compare against a monolithic reference sharing the exact same discrete
operators (lambda_disc, D1_symbol), at each N_sub in {509, 256, 128, 64, 32, 16, 8}, fixed
N_p=6, tau=2*c*k_F (Gate E4's own default).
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
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

DX = BOXSIZE / RES_PM
CS = 1.0
K_F = 2 * onp.pi / BOXSIZE
TAU = hyperbolic.critical_damping(CS, K_F)
K_NYQ_RESPM = onp.pi * RES_PM / BOXSIZE
# The true per-step CFL-derived m_n varies substantially across BullFrog steps (measured directly:
# [967, 561, 444, 385, 354, 344] for this fiducial config -- NOT uniform, since BullFrog steps are
# uniform in D, not eta). A uniform n_sub applied to every step must be >= 967 to keep EVERY step
# CFL-stable; using a smaller uniform value deliberately violates CFL on the early step(s) first,
# by design -- this scan exists to see empirically what that costs (graceful accuracy loss vs
# outright numerical blowup), not to stay safely within the CFL floor.
N_SUB_LIST = [967, 480, 240, 120, 60, 30, 15]


def _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2):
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

    print(f"tau = {TAU:.5f}, cs={CS}, k_F={K_F:.5f}")
    print(f"eta_BullFrogStep (avg) ~ eta_total/{N_P}")

    pos_mono = _run_monolithic_matched(cosmo, q, grad_phi_ini, grad_inv_mu2)

    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, driver.bullfrog_schedule(
        cosmo, A_INI, A_END, N_P, dtype_num=64)["all_a"]))
    results = []
    for n_sub in N_SUB_LIST:
        try:
            out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE, RES_PM,
                                      A_INI, A_END, N_P, cs=CS, tau=TAU, n_sub_override=n_sub,
                                      check_momentum=False)
            pos = onp.asarray(jnp.asarray(out["pos"]).reshape(-1, 3))
            if not onp.all(onp.isfinite(pos)):
                raise FloatingPointError("non-finite positions (numerical blowup)")
            max_1mr, max_pdev = compare(pos, pos_mono, n_part_tot)
            status = "ok"
        except (FloatingPointError, AssertionError) as e:
            max_1mr = max_pdev = float("nan")
            status = f"FAILED: {e}"

        # per-step deta for this n_sub (schedule is non-uniform in eta -- use the WORST-CASE
        # (largest) per-step deta for the ghost-width estimate, since that's what a fixed ghost
        # width must be sized against across all BullFrog steps)
        deta_per_step = d_etas / n_sub
        deta_worst = float(deta_per_step.max())
        ghost_width_phys = CS * n_sub * deta_worst  # = CS * that step's own eta span
        ghost_width_cells = ghost_width_phys / DX
        row = {"n_sub": n_sub, "deta_worst": deta_worst, "max_1-r": max_1mr, "max_|Pratio-1|": max_pdev,
              "ghost_width_phys_Mpc_h": ghost_width_phys, "ghost_width_cells": ghost_width_cells,
              "deta_over_deta_max_cfl": deta_worst / deta_max, "status": status}
        results.append(row)
        print(f"n_sub={n_sub:4d}  deta_worst={deta_worst:8.3f}  deta/deta_max_cfl={deta_worst/deta_max:6.2f}  "
              f"1-r={max_1mr:.3e}  Pdev={max_pdev:.3e}  ghost~{ghost_width_phys:7.1f} Mpc/h ({ghost_width_cells:.1f} cells)  [{status}]")

    with open(RESULTS_DIR / "nsub_scan.json", "w") as f:
        json.dump({"config": {"res_pm": RES_PM, "cs": CS, "tau": TAU, "n_p": N_P}, "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
