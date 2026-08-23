"""Buffer-width convergence test (RESULTS.md, "sixteenth session"), corrected per the user's own
spec after three errors were found in the fifteenth session's non-periodicity attempt: (1) ghosts
must be 2LPT-predicted at the CURRENT growth factor D, not frozen at the IC; (2) must warm-start
from the elliptic solution (production convention), not a cold start; (3) elapsed time must be the
actual production schedule (Np=6 BullFrog steps spanning z=49->0), not an arbitrarily short window.

Design: (A) reference -- evolve a periodic SUPER-box fully (z=49->0, production config: Np=6,
cs=1, tau=2*c*k_F, `driver.run_no_split`'s own dynamics), extract the central CUBIC sub-region's
density. (B) sub-box as its own periodic box (what any FFT/elliptic code must do) -- extract that
sub-region's OWN Lagrangian particles (by q-index, a genuine cube -- NOT a slab, since
`scatter`/`gather` require an ISOTROPIC res/boxsize, so the sub-region must be cubic to use them
directly) and evolve as an independent periodic box of matching physical size. (C) core+buffer
(also cubic), evolved with an OPEN boundary on all SIX faces: interior evolves via real N-body
dynamics (real 2LPT-displaced particles, real CIC deposit, real hyperbolic.step), and the Dirichlet
ghost values on each of the 6 faces come from phi_2lpt -- the 2LPT-PREDICTED density (analytic, no
full N-body needed) over the WHOLE super-box, Poisson-solved ONCE per BullFrog step at that step's
current D (cheap: one FFT of an analytic density field) -- READ OFF at the core+buffer boundary.

Deliberately scaled down from the user's suggested 384^3/L=2000 super-box to keep this tractable in
remaining session time: RES_SUPER=256, BOXSIZE_SUPER=2000 (dx=7.8125, close to but not identical to
production's 5.208). Core sub-box RES=128 (BOXSIZE=1000, matching the user's spec exactly).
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

from hyppm import driver, forcesplit, hyperbolic, diagnostics
from hyppm.operators import gradient

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

BOXSIZE_SUPER = 2000.0
RES_SUPER = 256  # RES_SUPER=320 (dx=6.25) also validated (RESULTS.md "sixteenth session" resolution
                 # check); RES_SUPER=384 (dx=5.208, exactly production) OOMs on this un-jitted loop
DX = BOXSIZE_SUPER / RES_SUPER  # 7.8125
RES_SUB_CORE = 128
BOXSIZE_SUB_CORE = RES_SUB_CORE * DX  # 1000.0, matches user's spec
LO_CORE = (RES_SUPER - RES_SUB_CORE) // 2  # 64
HI_CORE = LO_CORE + RES_SUB_CORE           # 192

Z_INIT = 49.0
A_INI = 1.0 / (1.0 + Z_INIT)
A_END = 1.0
N_P = 6
SEED = 0
COSMO_KWARGS = dict(Omega_c=0.259622, Omega_b=0.0488911, h=0.67742, n_s=0.96822, sigma8=0.8105)

CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
BUFFER_LIST_MPC = [0.0, 25.0, 50.0, 100.0, 200.0]  # reduced from the user's {0,12.5,25,50,100,200}


def build_super_box():
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=False)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
    cosmo = dj.cosmo
    q_grid = jnp.asarray(dj.q)
    grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
    print(f"q_grid shape: {q_grid.shape}, grad_phi_ini_grid shape: {grad_phi_ini_grid.shape}")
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


def extract_cube(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi):
    """Extract a genuine CUBIC sub-region [lo:hi)^3, shift q so the sub-box's own origin starts at
    0 on every axis (required for it to be used as its own independent, isotropic periodic box)."""
    q_local = q_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    q_local = q_local - jnp.asarray([lo * DX, lo * DX, lo * DX])
    grad_phi_ini_local = grad_phi_ini_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    grad_inv_mu2_local = grad_inv_mu2_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    return q_local, grad_phi_ini_local, grad_inv_mu2_local


def run_periodic_subbox(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi):
    """(B): the core cube evolved as its own independent periodic box."""
    q_sub, grad_phi_ini_sub, grad_inv_mu2_sub = extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_sub = hi - lo
    boxsize_sub = res_sub * DX
    out = driver.run_no_split(cosmo, q_sub, grad_phi_ini_sub, grad_inv_mu2_sub, boxsize_sub, res_sub,
                              A_INI, A_END, N_P, cs=CS, tau=TAU, check_momentum=False)
    return jnp.asarray(out["pos"]).reshape(-1, 3), q_sub.shape[0], boxsize_sub, res_sub


def apply_laplacian_open_xyz(phi, dx, ghosts):
    """7-point Laplacian, OPEN (non-periodic) on all 3 axes using externally supplied ghost faces.
    ghosts: dict with keys 'x_lo','x_hi','y_lo','y_hi','z_lo','z_hi', each a 2D array matching the
    two transverse axes' extent. Reduces to the standard periodic stencil if every ghost equals
    the array's own wraparound value (same identity verified for the 1-axis version earlier this
    session, to 0.0 exactly)."""
    phi_xm1 = jnp.concatenate([ghosts["x_lo"][None, :, :], phi[:-1, :, :]], axis=0)
    phi_xp1 = jnp.concatenate([phi[1:, :, :], ghosts["x_hi"][None, :, :]], axis=0)
    phi_ym1 = jnp.concatenate([ghosts["y_lo"][:, None, :], phi[:, :-1, :]], axis=1)
    phi_yp1 = jnp.concatenate([phi[:, 1:, :], ghosts["y_hi"][:, None, :]], axis=1)
    phi_zm1 = jnp.concatenate([ghosts["z_lo"][:, :, None], phi[:, :, :-1]], axis=2)
    phi_zp1 = jnp.concatenate([phi[:, :, 1:], ghosts["z_hi"][:, :, None]], axis=2)
    lap = -6.0 * phi + phi_xm1 + phi_xp1 + phi_ym1 + phi_yp1 + phi_zm1 + phi_zp1
    return lap / dx ** 2


def sanity_check_open_matches_periodic():
    from hyppm.operators import apply_laplacian
    rng = onp.random.default_rng(0)
    phi = jnp.asarray(rng.normal(size=(12, 12, 12)))
    lap_periodic = apply_laplacian(phi, 1.0)
    ghosts = {"x_lo": phi[-1], "x_hi": phi[0], "y_lo": phi[:, -1], "y_hi": phi[:, 0],
             "z_lo": phi[:, :, -1], "z_hi": phi[:, :, 0]}
    lap_open_as_periodic = apply_laplacian_open_xyz(phi, 1.0, ghosts)
    max_diff = float(jnp.max(jnp.abs(lap_periodic - lap_open_as_periodic)))
    print(f"sanity check (6-face open-as-periodic vs true periodic): max|diff| = {max_diff:.3e}")
    assert max_diff < 1e-12, "6-face open-boundary Laplacian does not reduce to periodic correctly"


def subcycle_for_step(cosmo, schedule, n):
    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))
    m = int(onp.round(d_etas[n] / deta_max))
    m = max(m, 4)
    return d_etas[n] / m, m


def run_open_buffered_subbox(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi):
    """(C): core+buffer cube [lo:hi)^3, real N-body interior + 6-face OPEN boundary, ghosts =
    2LPT-predicted phi over the WHOLE super-box, Poisson-solved once per BullFrog step at that
    step's current D, read off at each of the 6 faces."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RES_SUPER, BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo - 1) % RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_full[hi % RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_full[lo:hi, hi % RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % RES_SUPER],
            "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % RES_SUPER],
        }

        deta_n_val, m_n_val = subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = apply_laplacian_open_xyz(phi, DX, ghosts)
            num = 2.0 * phi - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res)
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


def main():
    sanity_check_open_matches_periodic()

    t_setup0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box()
    print(f"setup: {time.time()-t_setup0:.1f}s")

    t0 = time.time()
    pos_super, n_part_super = run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    print(f"(A) reference super-box run: {time.time()-t0:.1f}s")

    mesh_super = jnp.zeros((RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, RES_SUPER, BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[LO_CORE:HI_CORE, LO_CORE:HI_CORE, LO_CORE:HI_CORE])

    t0 = time.time()
    pos_b, n_part_b, boxsize_b, res_b = run_periodic_subbox(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, LO_CORE, HI_CORE)
    print(f"(B) periodic sub-box run: {time.time()-t0:.1f}s")
    mesh_b = jnp.zeros((res_b,) * 3, dtype=jnp.float64)
    delta_b = onp.asarray(scatter(mesh_b, pos_b, n_part_b, res_b, boxsize_b, dtype_num=64, worder=2))

    results = {}
    for b in BUFFER_LIST_MPC:
        buf_cells = int(round(b / DX))
        lo_cb = LO_CORE - buf_cells
        hi_cb = HI_CORE + buf_cells
        print(f"\n--- buffer b={b} Mpc/h ({buf_cells} cells): core+buffer [{lo_cb}:{hi_cb})^3 ---")
        t0 = time.time()
        pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb)
        print(f"(C) open+buffered run (b={b}): {time.time()-t0:.1f}s")

        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + RES_SUB_CORE,
                                    buf_cells:buf_cells + RES_SUB_CORE,
                                    buf_cells:buf_cells + RES_SUB_CORE]

        diff = delta_c_core - delta_ref_core
        rel_rms = float(onp.linalg.norm(diff) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        diff_b = delta_b - delta_ref_core
        rel_rms_b = float(onp.linalg.norm(diff_b) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        print(f"b={b}: rel_rms (C vs A) = {rel_rms:.4f}   rel_rms (B vs A, same for all b) = {rel_rms_b:.4f}")

        results[str(b)] = {"buffer_mpc": b, "buf_cells": buf_cells, "rel_rms_C_vs_A": rel_rms,
                           "rel_rms_B_vs_A": rel_rms_b}

    with open(RESULTS_DIR / "buffer_width_test.json", "w") as f:
        json.dump({"config": {"res_super": RES_SUPER, "boxsize_super": BOXSIZE_SUPER,
                              "res_sub_core": RES_SUB_CORE, "n_p": N_P, "tau": TAU},
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
