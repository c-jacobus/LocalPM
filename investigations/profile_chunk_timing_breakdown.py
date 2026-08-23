"""Fine-grained timing breakdown of a single chunk's dynamics (this session, chasing the user's
speed target of ~30s/chunk at res_super=512). Hypothesis: the per-BullFrog-step ghost computation
(`x_2lpt_full = q_full_flat + psi_2lpt(...)`; `delta_2lpt_full = scatter(...)` on the FULL
512^3/134M-particle super-box; `phi_2lpt_full = fft_poisson_solve(...)` on the full 512^3 mesh) is
IDENTICAL across all 8 chunks for a given step (it depends only on D_mid/E_mid, the step's own
growth factor -- not on which chunk is being processed), yet is currently recomputed independently
by EVERY chunk, 6 times each, 8 chunks = 48 total full-superbox FFT-Poisson solves when only 6
(shared) are actually necessary. If confirmed dominant, caching phi_2lpt_full per step (computed
once, reused by all 8 chunks) should give close to an 8x speedup on that component.

Duplicates `_run_open_buffered_subbox_core`'s own per-step body (not importable piecemeal -- it's
a closure inside a larger function) with `.block_until_ready()` synchronization points inserted
around each named phase, run for ONE chunk (0,1,0) at the current production buf=100 Mpc/h config.
"""
import time
import gc

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from multi_chunk_tiling import extract_cube_general, wrap_idx
from discodj.core.scatter_and_gather import scatter, gather

TAG = "512_seed1"
RES_SUPER = 512
BOXSIZE_SUPER = 1000.0
RES_SUB_CORE = 256
BUF_CELLS = 51
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32
RES_LOCAL_512 = RES_SUB_CORE + 2 * BUF_CELLS
CHUNK_SIZE_LOCAL_512 = RES_LOCAL_512 ** 2

IX, IY, IZ = 0, 1, 0


def bt(x):
    """block_until_ready, works on pytrees of arrays or plain arrays."""
    jax.block_until_ready(x)
    return x


def main():
    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.RES_SUB_CORE = RES_SUB_CORE
    bwt.DX = BOXSIZE_SUPER / RES_SUPER
    dx = bwt.DX

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(TAG)

    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, IX, IY, IZ)
    lo_x_b, hi_x_b = lo_x - BUF_CELLS, hi_x + BUF_CELLS
    lo_y_b, hi_y_b = lo_y - BUF_CELLS, hi_y + BUF_CELLS
    lo_z_b, hi_z_b = lo_z - BUF_CELLS, hi_z + BUF_CELLS
    res_local = hi_x_b - lo_x_b

    q_l, gp_l, gm_l = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b)
    q_l, gp_l, gm_l = bt(q_l), bt(gp_l), bt(gm_l)

    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
    gc.collect()
    jax.clear_caches()

    gpu = jax.devices("gpu")[0]
    q_full_flat = bt(jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu))
    gp_full_flat = bt(jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu))
    gm_full_flat = bt(jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu))
    del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.clear_caches()
    n_part_full = q_full_flat.shape[0]

    dtype = jnp.float64
    n_part_local = q_l.shape[0]
    boxsize_local = res_local * dx

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_l, gp_l, gm_l, bwt.A_INI)
    x, pi = bt(x.astype(dtype)), bt(pi.astype(dtype))

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = bt(scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64,
                        worder=2, chunk_size=CHUNK_SIZE_LOCAL_512))
    phi = bt(driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype))
    phi_prev = phi

    idx_x = wrap_idx(lo_x_b, hi_x_b, RES_SUPER)
    idx_y = wrap_idx(lo_y_b, hi_y_b, RES_SUPER)
    idx_z = wrap_idx(lo_z_b, hi_z_b, RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x_b - 1) % RES_SUPER), int((hi_x_b - 1) % RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y_b - 1) % RES_SUPER), int((hi_y_b - 1) % RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z_b - 1) % RES_SUPER), int((hi_z_b - 1) % RES_SUPER)

    t_ghost_total, t_local_total, t_substep_total, t_force_total = 0.0, 0.0, 0.0, 0.0

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)

        t0 = time.time()
        x_mid = bt(x + ddrift1_n * pi)
        t_drift = time.time() - t0

        t0 = time.time()
        mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = bt(scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                                  dtype_num=64, worder=2, chunk_size=CHUNK_SIZE_LOCAL_512))
        t_local_scatter = time.time() - t0
        t_local_total += t_local_scatter

        t0 = time.time()
        x_2lpt_full = bt(q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat))
        mesh0_super = jnp.zeros((RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = bt(scatter(mesh0_super, x_2lpt_full, n_part_full, RES_SUPER, BOXSIZE_SUPER,
                                     dtype_num=64, worder=2, chunk_size=CHUNK_SIZE_FULL_512))
        phi_2lpt_full = bt(driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER))
        t_ghost = time.time() - t0
        t_ghost_total += t_ghost

        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        t0 = time.time()
        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            lphi = bwt.apply_laplacian_open_xyz(phi_c, bwt.DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev_c
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            return (phi_next, phi_c), None
        (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)
        phi_c, phi_prev_c = bt(phi_c), bt(phi_prev_c)
        t_substep = time.time() - t0
        t_substep_total += t_substep

        t0 = time.time()
        acc_grid = [-gradient(phi_c, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = bt(jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                     boxsize=boxsize_local, dtype_num=64, worder=2,
                                     chunk_size=CHUNK_SIZE_LOCAL_512)
                             for ax in range(3)], axis=-1))
        t_force = time.time() - t0
        t_force_total += t_force

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi, phi, phi_prev = bt(x1), bt(pi1), phi_c, phi_prev_c

        print(f"  step {n}: drift={t_drift:.2f}s local_scatter={t_local_scatter:.2f}s "
             f"GHOST={t_ghost:.2f}s substep_scan(m={m_n_val})={t_substep:.2f}s force={t_force:.2f}s")

    total = t_ghost_total + t_local_total + t_substep_total + t_force_total
    print(f"\n=== totals over {bwt.N_P} steps ===")
    print(f"  ghost computation (redundant across chunks): {t_ghost_total:.2f}s "
         f"({100*t_ghost_total/total:.1f}%)")
    print(f"  local scatter (delta_actual):                {t_local_total:.2f}s "
         f"({100*t_local_total/total:.1f}%)")
    print(f"  substep scan (field solve):                  {t_substep_total:.2f}s "
         f"({100*t_substep_total/total:.1f}%)")
    print(f"  force gather:                                 {t_force_total:.2f}s "
         f"({100*t_force_total/total:.1f}%)")
    print(f"  TOTAL (excludes IC/setup):                    {total:.2f}s")


if __name__ == "__main__":
    main()
