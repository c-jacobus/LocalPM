"""Per-phase profiling of lightcone_run_chunk_buffered.run_chunk_buffered, split into: (1) one-time
super-box IC build (shared, cached, NOT part of the per-chunk cost); (2) per-chunk IC extraction
(slicing q_local/gp_local/gm_local from the cached super-box); (3) per-step ghost-potential
computation (_compute_ghost_phi, a full-super-box FFT-based Poisson solve); (4) per-step substep
relaxation scan (incl. warmstart); (5) per-step gather+kick+drift+inflow-BC; (6) final lightcone
selection. Times each phase separately across all N_P steps so the actual bottleneck is visible."""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_geometry import build_lightcone_geometry
from lightcone_selection import select_lightcone_shell
from lightcone_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, RES_SUPER, RES_SUB_CORE, OFFSET, DX, A_INI,
)
from lightcone_run_chunk_buffered import (
    BOXSIZE_CHUNK, N_P, CS, TAU, WARMSTART_STEP0_DEFAULT, WARMSTART_PER_STEP_DEFAULT,
    BUFFER_MPC_DEFAULT, SHELL_WIDTH_DEFAULT, CHUNK_SIZE_FULL,
    cheap_cosmo, extract_cube_general_numpy, wrap_idx_np, _compute_ghost_phi,
)


def profile_chunk(ix, iy, n_p=N_P, iz=0, buffer_mpc=BUFFER_MPC_DEFAULT,
                  shell_width=SHELL_WIDTH_DEFAULT, warmstart_step0=WARMSTART_STEP0_DEFAULT,
                  warmstart_per_step=WARMSTART_PER_STEP_DEFAULT):
    times = {}
    t_build0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    jax.block_until_ready(q_grid)
    times["superbox_ic_build_or_load"] = time.time() - t_build0

    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]
    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    z_near = float(r_to_z(r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))

    buf_cells = int(round(buffer_mpc / DX))
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])

    t_extract0 = time.time()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    jax.block_until_ready(q_local)
    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full_flat.shape[0]
    n_part_local = q_local.shape[0]
    jax.block_until_ready(q_full_flat)
    times["per_chunk_extraction"] = time.time() - t_extract0

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    jax.block_until_ready(phi)
    phi_prev = phi

    if shell_width > 0:
        shell_lo = shell_width * DX
        shell_hi = (res_local - shell_width) * DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    idx_x = wrap_idx_np(lo_x, hi_x, RES_SUPER)
    idx_y = wrap_idx_np(lo_y, hi_y, RES_SUPER)
    idx_z = wrap_idx_np(lo_z, hi_z, RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RES_SUPER), int(hi_x % RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RES_SUPER), int(hi_y % RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RES_SUPER), int(hi_z % RES_SUPER)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    times["ghost_compute"] = 0.0
    times["substep_relax"] = 0.0
    times["gather_kick_drift"] = 0.0
    times["inflow_bc"] = 0.0
    m_n_vals = []

    history = [{"a": A_INI, "pos": onp.asarray(x)}]
    t_dyn0 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        t0 = time.time()
        phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          n_part_full, RES_SUPER, BOXSIZE_SUPER, CHUNK_SIZE_FULL)
        jax.block_until_ready(phi_2lpt_full)
        times["ghost_compute"] += time.time() - t0

        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        m_n_vals.append(m_n_val)
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev_c
                  + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            return (phi_next, phi_c), None

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        t0 = time.time()
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)
        jax.block_until_ready(phi)
        times["substep_relax"] += time.time() - t0

        t0 = time.time()
        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        jax.block_until_ready(x1)
        times["gather_kick_drift"] += time.time() - t0

        t0 = time.time()
        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, gp_local, gm_local)
            pi_2lpt_local_new = gp_local + dEdD_new * gm_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
        jax.block_until_ready(x1)
        times["inflow_bc"] += time.time() - t0

        x, pi = x1, pi1
        history.append({"a": float(schedule["all_a"][n + 1]), "pos": onp.asarray(x)})

    times["dynamics_total"] = time.time() - t_dyn0

    t_sel0 = time.time()
    sel = select_lightcone_shell(history, comoving_dist, observer_pos=onp.zeros(3),
                                 global_offset=global_offset)
    times["selection"] = time.time() - t_sel0

    times["m_n_vals"] = m_n_vals
    times["dynamics_excl_ic"] = times["dynamics_total"] + times["selection"]
    return times


if __name__ == "__main__":
    import sys
    ix, iy = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 2)
    t = profile_chunk(ix, iy)
    print(f"=== chunk ({ix},{iy}) profile ===")
    for k, v in t.items():
        if k == "m_n_vals":
            print(f"  m_n_vals: {v}")
        else:
            print(f"  {k}: {v:.2f}s")
    print(f"TOTAL excl. one-time superbox build: "
         f"{t['per_chunk_extraction']+t['dynamics_total']+t['selection']:.2f}s")
    print(f"TOTAL excl. superbox build AND per-chunk extraction (dynamics+selection only): "
         f"{t['dynamics_excl_ic']:.2f}s")
    print("DONE")
