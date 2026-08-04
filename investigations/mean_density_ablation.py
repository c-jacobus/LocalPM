"""Mean-density (delta-bar) ablation at fixed b=50 (RESULTS.md, "sixteenth session" follow-up) --
a tractable slice of the user's "separate-universe delta-bar + T_ij" ablation (the full linear
tidal tensor T_ij is not attempted here given remaining time; this isolates delta-bar alone).

`hyperbolic.step`'s own `_project_zero_mode` forcibly zeros the source's LOCAL mean every substep
(justified in hyperbolic.py's docstring: for a full PERIODIC box, delta's box-mean is exactly zero
by definition, so removing it only strips unphysical CIC shot noise). But for an OPEN core+buffer
sub-region, the local mean of delta over just that sub-volume is generally NONZERO -- a genuine
large-scale over/under-density of that particular patch relative to the global cosmic mean, exactly
the kind of large-scale information a "separate universe" delta-bar correction is meant to
preserve. `run_open_buffered_subbox` currently zeros this every substep (matching hyperbolic.step's
existing behavior via delta_res = delta_actual - mean(delta_actual)), which may be discarding real
signal rather than noise in this OPEN (not periodic) context. Tests: does NOT zeroing the local
mean (keeping the actual local density offset as a real source term) improve on the b=50 baseline?
"""
import json
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit
from hyppm.operators import gradient

import buffer_width_test as bwt

RESULTS_DIR = Path("/home/users/jacobus/LocalPM/results/p_suite")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

B_FIXED = 50.0


def run_open_buffered_subbox_meanmode(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, zero_mean):
    """Same as buffer_width_test.run_open_buffered_subbox, but with zero_mean selectable: True
    (current default -- zero the local source mean every substep) or False (keep the true local
    mean density offset as a real source term)."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = bwt.extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * bwt.DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo - 1) % bwt.RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_full[hi % bwt.RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % bwt.RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_full[lo:hi, hi % bwt.RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % bwt.RES_SUPER],
        }

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = (delta_actual - jnp.mean(delta_actual)) if zero_mean else delta_actual
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = 2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res)
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


def main():
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super = bwt.run_reference_super(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)

    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE])

    # sanity: what IS the core+buffer region's own true local mean density contrast, relative to
    # the box mean, per the reference super-box's own particles? (informative, not gating)
    buf_cells = int(round(B_FIXED / bwt.DX))
    lo_cb, hi_cb = bwt.LO_CORE - buf_cells, bwt.HI_CORE + buf_cells
    delta_cb_ref = onp.asarray(delta_super[lo_cb:hi_cb, lo_cb:hi_cb, lo_cb:hi_cb])
    print(f"true local mean(delta) in core+buffer region (reference): {float(onp.mean(delta_cb_ref)):.5f}")

    results = {}
    for zero_mean in [True, False]:
        pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_meanmode(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, zero_mean)
        mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
        delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
        delta_c_core = delta_c_full[buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE,
                                    buf_cells:buf_cells + bwt.RES_SUB_CORE]
        rel_rms = float(onp.linalg.norm(delta_c_core - delta_ref_core) / (onp.linalg.norm(delta_ref_core) + 1e-300))
        label = "zero_mean=True (current default)" if zero_mean else "zero_mean=False (keep local delta-bar)"
        print(f"{label}: rel_rms = {rel_rms:.4f}")
        results[str(zero_mean)] = rel_rms

    with open(RESULTS_DIR / "mean_density_ablation.json", "w") as f:
        json.dump({"config": {"buffer_mpc": B_FIXED}, "true_local_mean_delta": float(onp.mean(delta_cb_ref)),
                  "results": results}, f, indent=2)


if __name__ == "__main__":
    main()
