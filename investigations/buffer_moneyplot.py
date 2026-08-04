"""Task 2 (RESULTS.md, "seventeenth session"): the actual buffer-test claim, properly measured.
rel_rms (used in buffer_width_test.py) is a single real-space scalar dominated by small-scale
phase chaos -- it hides the claim, which lives entirely at k < k_F(core) = 2*pi/L_core, a handful
of modes that contribute almost nothing to a real-space RMS. This computes P(k) and r(k) for (A)
the super-box reference, (B) the periodic sub-box, (C) the open+buffered sub-box, k-binned, and
reports the k<k_F(core) band SEPARATELY from k>k_F(core) -- the money plot: B has IDENTICALLY ZERO
power below k_F(core) by construction (a periodic box literally cannot resolve modes longer than
itself); C should track A there.

Per the user's design note: L_super/L_core=2 (as in buffer_width_test.py) gives only ~18 modes
below k_F(core) -- thin. Uses L_super=4000 (ratio 4) at REDUCED resolution instead (only the large
modes matter for this specific question, so a coarse mesh is fine): RES_SUPER=128, dx=31.25.
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter

from hyppm import driver, forcesplit, hyperbolic, diagnostics

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_SUPER = 4000.0
RES_SUPER = 128
DX = BOXSIZE_SUPER / RES_SUPER  # 31.25 -- coarse; only large-scale modes matter for this test
RES_SUB_CORE = 32
BOXSIZE_SUB_CORE = RES_SUB_CORE * DX  # 1000.0, matches L_core=1000 (ratio 4 to L_super)
LO_CORE = (RES_SUPER - RES_SUB_CORE) // 2
HI_CORE = LO_CORE + RES_SUB_CORE

Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
K_F_CORE = 2 * onp.pi / BOXSIZE_SUB_CORE
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
B_FIXED_LIST = [0.0, 100.0]  # in dx=31.25 units this is 0 and ~3 cells -- coarse mesh limits buffer resolution


def build_super_box():
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q_grid = jnp.asarray(dj.q)
    grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
    if q_grid.ndim == 2:
        q_grid = q_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_phi_ini_grid = grad_phi_ini_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid):
    q = q_grid.reshape(-1, 3)
    grad_phi_ini = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2 = grad_inv_mu2_grid.reshape(-1, 3)
    out = driver.run_no_split(cosmo, q, grad_phi_ini, grad_inv_mu2, BOXSIZE_SUPER, RES_SUPER,
                              A_INI, A_END, N_P, cs=CS, tau=TAU, check_momentum=False)
    return jnp.asarray(out["pos"]).reshape(-1, 3), q.shape[0]


def bkr_and_pk(delta_a, delta_b, boxsize, n_bins=None):
    k_r, r_k, nm_r = diagnostics.cross_correlation_coefficient(delta_a, delta_b, boxsize)
    k_t, p_a, nm_t = diagnostics.power_spectrum(delta_a, boxsize)
    _, p_b, _ = diagnostics.power_spectrum(delta_b, boxsize)
    return k_r, r_k, nm_r, k_t, p_a, p_b, nm_t


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box()
    print(f"k_F(super)={K_F_SUPER:.5f}, k_F(core)={K_F_CORE:.5f}, ratio L_super/L_core=4")

    pos_super, n_part_super = run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    mesh_super = jnp.zeros((RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, RES_SUPER, BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE])

    # Reimplemented directly (not reusing buffer_width_test.py's helpers) against THIS script's
    # own RES_SUPER/BOXSIZE_SUPER/DX module-level constants, to avoid cross-module constant drift.
    q_local = q_grid[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE, :].reshape(-1, 3)
    q_local = q_local - jnp.asarray([LO_CORE * DX, LO_CORE * DX, LO_CORE * DX])
    grad_phi_ini_local = grad_phi_ini_grid[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE, :].reshape(-1, 3)
    grad_inv_mu2_local = grad_inv_mu2_grid[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE, :].reshape(-1, 3)
    out_b = driver.run_no_split(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
                                BOXSIZE_SUB_CORE, RES_SUB_CORE, A_INI, A_END, N_P, cs=CS, tau=TAU, check_momentum=False)
    pos_b = jnp.asarray(out_b["pos"]).reshape(-1, 3)
    mesh_b = jnp.zeros((RES_SUB_CORE,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, q_local.shape[0], RES_SUB_CORE, BOXSIZE_SUB_CORE, dtype_num=64, worder=2))

    def apply_laplacian_open_xyz(phi, dx, ghosts):
        phi_xm1 = jnp.concatenate([ghosts["x_lo"][None, :, :], phi[:-1, :, :]], axis=0)
        phi_xp1 = jnp.concatenate([phi[1:, :, :], ghosts["x_hi"][None, :, :]], axis=0)
        phi_ym1 = jnp.concatenate([ghosts["y_lo"][:, None, :], phi[:, :-1, :]], axis=1)
        phi_yp1 = jnp.concatenate([phi[:, 1:, :], ghosts["y_hi"][:, None, :]], axis=1)
        phi_zm1 = jnp.concatenate([ghosts["z_lo"][:, :, None], phi[:, :, :-1]], axis=2)
        phi_zp1 = jnp.concatenate([phi[:, :, 1:], ghosts["z_hi"][:, :, None]], axis=2)
        lap = -6.0 * phi + phi_xm1 + phi_xp1 + phi_ym1 + phi_yp1 + phi_zm1 + phi_zp1
        return lap / dx ** 2

    def subcycle_for_step(cosmo, schedule, n):
        d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
        deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
        m = int(onp.round(d_etas[n] / deta_max))
        return d_etas[n] / max(m, 4), max(m, 4)

    from discodj.core.scatter_and_gather import gather
    from hyppm.operators import gradient

    def run_open(lo, hi):
        q_l = q_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
        q_l = q_l - jnp.asarray([lo * DX, lo * DX, lo * DX])
        gpi_l = grad_phi_ini_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
        gim_l = grad_inv_mu2_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
        res_l = hi - lo
        boxsize_l = res_l * DX
        q_full = q_grid.reshape(-1, 3)
        gpi_full = grad_phi_ini_grid.reshape(-1, 3)
        gim_full = grad_inv_mu2_grid.reshape(-1, 3)
        n_part_full = q_full.shape[0]
        dtype = jnp.float64
        n_part_l = q_l.shape[0]

        schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
        x, pi = driver.initial_state(cosmo, q_l, gpi_l, gim_l, A_INI)
        x, pi = x.astype(dtype), pi.astype(dtype)
        shape_l = (res_l,) * 3
        delta0 = scatter(jnp.zeros(shape_l, dtype=dtype), x, n_part_l, res_l, boxsize_l, dtype_num=64, worder=2)
        phi = driver.fft_poisson_solve(delta0, boxsize_l).astype(dtype)
        phi_prev = phi

        for n in range(N_P):
            alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
            ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
            D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
            E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
            x_mid = x + ddrift1_n * pi
            delta_actual = scatter(jnp.zeros(shape_l, dtype=dtype), x_mid, n_part_l, res_l, boxsize_l, dtype_num=64, worder=2)

            x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, gpi_full, gim_full)
            delta_2lpt_full = scatter(jnp.zeros((RES_SUPER,) * 3, dtype=dtype), x_2lpt_full, n_part_full,
                                      RES_SUPER, BOXSIZE_SUPER, dtype_num=64, worder=2)
            phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_2lpt_full[(lo - 1) % RES_SUPER, lo:hi, lo:hi],
                "x_hi": phi_2lpt_full[hi % RES_SUPER, lo:hi, lo:hi],
                "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % RES_SUPER, lo:hi],
                "y_hi": phi_2lpt_full[lo:hi, hi % RES_SUPER, lo:hi],
                "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % RES_SUPER],
                "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % RES_SUPER],
            }
            deta_val, m_val = subcycle_for_step(cosmo, schedule, n)
            for _ in range(m_val):
                delta_res = delta_actual - jnp.mean(delta_actual)
                lphi = apply_laplacian_open_xyz(phi, DX, ghosts)
                num = 2.0 * phi - (1.0 - 0.5 * TAU * deta_val) * phi_prev + CS ** 2 * deta_val ** 2 * (lphi - delta_res)
                phi_next = num / (1.0 + 0.5 * TAU * deta_val)
                phi, phi_prev = phi_next, phi
            acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
            A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_l, res=res_l, boxsize=boxsize_l,
                                      dtype_num=64, worder=2) for ax in range(3)], axis=-1)
            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            x, pi = x1, pi1
        return x.reshape(-1, 3), n_part_l, boxsize_l, res_l

    results = {}
    for buf in B_FIXED_LIST:
        buf_cells = int(round(buf / DX))
        lo_cb, hi_cb = LO_CORE - buf_cells, HI_CORE + buf_cells
        print(f"\n=== buffer={buf} ({buf_cells} cells), core+buffer [{lo_cb}:{hi_cb}) ===")
        pos_c, n_part_c, boxsize_c, res_c = run_open(lo_cb, hi_cb)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + RES_SUB_CORE, buf_cells:buf_cells + RES_SUB_CORE,
                                    buf_cells:buf_cells + RES_SUB_CORE]

        for name, delta_test in [("B_periodic", delta_b), ("C_open", delta_c_core)]:
            k_r, r_k, nm_r, k_t, p_test, p_ref, nm_t = bkr_and_pk(delta_test, delta_ref_core, BOXSIZE_SUB_CORE)
            print(f"\n--- {name} (buffer={buf}) ---")
            print(f"{'k':>8} {'1-r(k)':>10} {'P_test':>12} {'P_ref':>12} {'P_ratio':>10}")
            rows = []
            for i in range(len(k_r)):
                if nm_r[i] == 0:
                    continue
                pr = float(p_test[i] / p_ref[i]) if p_ref[i] > 0 else float("nan")
                below = k_r[i] < K_F_CORE
                marker = " <-- below k_F(core)" if below else ""
                print(f"{k_r[i]:8.5f} {1 - r_k[i]:10.5f} {p_test[i]:12.4e} {p_ref[i]:12.4e} {pr:10.4f}{marker}")
                rows.append({"k": float(k_r[i]), "one_minus_r": float(1 - r_k[i]), "P_test": float(p_test[i]),
                            "P_ref": float(p_ref[i]), "P_ratio": pr, "below_kF_core": bool(below)})
            results[f"{name}_buffer{buf}"] = rows

    with open(RESULTS_DIR / "buffer_moneyplot.json", "w") as f:
        json.dump({"config": {"res_super": RES_SUPER, "boxsize_super": BOXSIZE_SUPER,
                              "res_sub_core": RES_SUB_CORE, "boxsize_sub_core": BOXSIZE_SUB_CORE,
                              "k_f_super": K_F_SUPER, "k_f_core": K_F_CORE},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
