"""Follow-up to buffer_oracle_halo_test.py: the first attempt placed the 2LPT-ghost boundary
DIRECTLY at the edge of core+halo(w) -- conflating the halo-exchange width (fixing the mass-census
problem) with the field's own SEPARATE domain-of-dependence requirement (the ghost's own boundary-
VALUE error needs distance to decay via the elliptic relaxation, independent of whether the density
source itself has a complete census). Result was flat and poor with w (0.055-0.085, comparable to
the established Eulerian curve's own POOR buffer=50 point, not its good buffer=75-100 points) --
the "flat with w" signature is consistent with the mass-census part being fixed already at w=20,
but the field-decay part being unaddressed at ANY w tested, since no run had extra margin for it.

This version separates the two explicitly: `w_mpc` (Lagrangian halo/exchange width, oracle-sourced,
real mass deposited) and `field_buffer_mpc` (additional OUTER margin, zero mass deposited there --
a genuine vacuum shell, matching what an "unclaimed" outer region looks like in a real distributed
system -- where the ghost boundary condition is actually applied). Total local mesh extent =
core + w + field_buffer. Sweeps w in {20,40} against field_buffer in {0,40,60} to find the smallest
TOTAL extent that reproduces the established Eulerian buffer curve's own good accuracy.
"""
import json
import time
from pathlib import Path

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit
from hyppm.operators import gradient

import buffer_width_test as bwt
from buffer_kband_convergence import kbinned_diagnostics
from buffer_oracle_halo_test import run_reference_super_with_history

RESULTS_DIR = Path(__file__).resolve().parent.parent / "results" / "p_suite"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def masks_for(res_super, lo_core, hi_core, w_cells, fb_cells):
    """Three nested cubes: core (owned), core+w (halo, oracle-sourced, real mass), core+w+fb
    (ghost placement, NO extra mass beyond core+w -- a genuine vacuum shell)."""
    idx = onp.arange(res_super)
    lo_h, hi_h = lo_core - w_cells, hi_core + w_cells
    lo_g, hi_g = lo_h - fb_cells, hi_h + fb_cells
    in_core_1d = (idx >= lo_core) & (idx < hi_core)
    in_halo_1d = (idx >= lo_h) & (idx < hi_h)
    in_core_box = in_core_1d[:, None, None] & in_core_1d[None, :, None] & in_core_1d[None, None, :]
    in_halo_box = in_halo_1d[:, None, None] & in_halo_1d[None, :, None] & in_halo_1d[None, None, :]
    return (in_halo_box & ~in_core_box), (lo_h, hi_h), (lo_g, hi_g)


def run_oracle_halo_subbox_v2(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, w_mpc,
                              field_buffer_mpc, history_full):
    w_cells = int(round(w_mpc / bwt.DX))
    fb_cells = int(round(field_buffer_mpc / bwt.DX))
    lo_core, hi_core = bwt.LO_CORE, bwt.HI_CORE
    halo_mask, (lo_h, hi_h), (lo_g, hi_g) = masks_for(bwt.RES_SUPER, lo_core, hi_core, w_cells, fb_cells)
    halo_mask_flat = halo_mask.ravel()
    n_halo = int(halo_mask_flat.sum())

    res_local = hi_g - lo_g  # GHOST placed at the wider core+w+field_buffer extent
    boxsize_local = res_local * bwt.DX
    origin = jnp.asarray([lo_g * bwt.DX] * 3)

    q_core, gpi_core, ginv_core = bwt.extract_cube(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                                   lo_core, hi_core)
    q_core_local = q_core + jnp.asarray([lo_core * bwt.DX] * 3) - origin
    n_part_core = q_core_local.shape[0]

    q_full_flat = q_grid.reshape(-1, 3)
    grad_phi_ini_full_flat = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full_flat.shape[0]

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x_core, pi_core = driver.initial_state(cosmo, q_core_local, gpi_core, ginv_core, bwt.A_INI)
    x_core, pi_core = x_core.astype(dtype), pi_core.astype(dtype)
    shape_local = (res_local,) * 3

    def halo_positions_local(step_idx):
        if step_idx < 0:
            D_ini = float(schedule["all_D"][0])
            E_ini = float(forcesplit.growth_E(cosmo, bwt.A_INI))
            x_halo_full = (q_full_flat
                          + forcesplit.psi_2lpt(D_ini, E_ini, grad_phi_ini_full_flat, grad_inv_mu2_full_flat))
        else:
            x_halo_full = history_full[step_idx]["pos"]
        x_halo = x_halo_full[jnp.asarray(halo_mask_flat)]
        return jnp.mod(x_halo - origin, boxsize_local)

    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    x_core_wrapped = jnp.mod(x_core, boxsize_local)
    x_halo0 = halo_positions_local(-1)
    delta0 = scatter(mesh0_local, jnp.concatenate([x_core_wrapped, x_halo0], axis=0),
                     n_part_core + n_halo, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_core_mid = jnp.mod(x_core + ddrift1_n * pi_core, boxsize_local)
        x_halo_n = halo_positions_local(n - 1)  # lagged, matching a real once-per-step exchange

        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, jnp.concatenate([x_core_mid, x_halo_n], axis=0),
                               n_part_core + n_halo, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full_flat, grad_inv_mu2_full_flat)
        mesh0_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo_g - 1) % bwt.RES_SUPER, lo_g:hi_g, lo_g:hi_g],
            "x_hi": phi_2lpt_full[hi_g % bwt.RES_SUPER, lo_g:hi_g, lo_g:hi_g],
            "y_lo": phi_2lpt_full[lo_g:hi_g, (lo_g - 1) % bwt.RES_SUPER, lo_g:hi_g],
            "y_hi": phi_2lpt_full[lo_g:hi_g, hi_g % bwt.RES_SUPER, lo_g:hi_g],
            "z_lo": phi_2lpt_full[lo_g:hi_g, lo_g:hi_g, (lo_g - 1) % bwt.RES_SUPER],
            "z_hi": phi_2lpt_full[lo_g:hi_g, lo_g:hi_g, hi_g % bwt.RES_SUPER],
        }

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_core_mid, n_part_tot=n_part_core, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi_core1 = alpha_n * pi_core + beta_n * A_mid
        x_core1 = x_core_mid + ddrift2_n * pi_core1
        x_core, pi_core = x_core1, pi_core1

    return x_core.reshape(-1, 3), n_part_core, boxsize_local, res_local, origin


def main():
    t0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
    pos_super, n_part_super, history_full = run_reference_super_with_history(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid)
    print(f"setup+reference: {time.time()-t0:.1f}s", flush=True)

    mesh_super = jnp.zeros((bwt.RES_SUPER,) * 3, dtype=jnp.float64)
    delta_super = scatter(mesh_super, pos_super, n_part_super, bwt.RES_SUPER, bwt.BOXSIZE_SUPER,
                          dtype_num=64, worder=2)
    delta_ref_core = onp.asarray(delta_super[bwt.LO_CORE:bwt.HI_CORE, bwt.LO_CORE:bwt.HI_CORE,
                                             bwt.LO_CORE:bwt.HI_CORE])

    configs = [(20.0, 0.0), (20.0, 40.0), (20.0, 60.0), (40.0, 40.0), (40.0, 60.0), (20.0, 80.0)]
    results = {}
    for w, fb in configs:
        total = w + fb
        print(f"\n--- w={w} Mpc/h, field_buffer={fb} Mpc/h (total={total}) ---", flush=True)
        t0 = time.time()
        x_core, n_part_core, boxsize_local, res_local, origin = run_oracle_halo_subbox_v2(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, w, fb, history_full)
        print(f"  done, {time.time()-t0:.1f}s", flush=True)

        x_core_global = jnp.mod(x_core + origin, bwt.BOXSIZE_SUPER)
        mesh_core = jnp.zeros((bwt.RES_SUB_CORE,) * 3, dtype=jnp.float64)
        delta_core = onp.asarray(scatter(mesh_core, x_core_global - jnp.asarray(
            [bwt.LO_CORE * bwt.DX] * 3), n_part_core, bwt.RES_SUB_CORE, bwt.BOXSIZE_SUB_CORE,
            dtype_num=64, worder=2))

        rows = kbinned_diagnostics(delta_core, delta_ref_core, bwt.BOXSIZE_SUB_CORE, bwt.RES_SUB_CORE,
                                   k_max=0.1, b=total, n_bins=8)
        max_1mr = max(r["one_minus_r"] for r in rows)
        max_ampdev = max(abs(r["amp_ratio"] - 1) for r in rows)
        print(f"  w={w} fb={fb} total={total}: max(1-r) k<0.1={max_1mr:.5f}  "
             f"max|amp_ratio-1| k<0.1={max_ampdev:.5f}", flush=True)
        results[f"w{w}_fb{fb}"] = {"w_mpc": w, "field_buffer_mpc": fb, "total_mpc": total,
                                   "max_1mr": max_1mr, "max_ampdev": max_ampdev, "rows": rows}

    with open(RESULTS_DIR / "buffer_oracle_halo_test_v2.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nDONE", flush=True)


if __name__ == "__main__":
    main()
