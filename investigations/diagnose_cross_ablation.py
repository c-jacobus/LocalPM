"""Ablation harness for the "cross" artifact found in lightcone_density_slice.py's own raw
scatter output (a sharp, volume-spanning, axis-aligned line pair present at a roughly fixed
local-frame offset in nearly every buffered lightcone chunk, absent entirely in the OLD plain
periodic (no buffer/ghost) chunk run). Copies run_chunk_buffered's body verbatim but writes to a
CUSTOM output path (never touches the production cache) and adds toggles to isolate which part of
the buffer/ghost/open-BC/inflow-BC machinery is responsible: `use_ghosts=False` swaps the 6-face
2LPT ghost values for the chunk's own PERIODIC self-image (same open-BC Laplacian machinery, but
sourced as if the local box were periodic -- isolates the ghost VALUES/open-BC-operator channel
from the inflow-BC channel, which is independently toggled via the existing shell_width param).
"""
import functools
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_geometry import build_lightcone_geometry, COSMO_KWARGS
from lightcone_selection import select_lightcone_shell
from lightcone_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUB_CORE,
    OFFSET, DX, A_INI, CACHE_DIR,
)
from lightcone_run_chunk_buffered import (
    BOXSIZE_CHUNK, N_P, CS, TAU, WARMSTART_STEP0_DEFAULT, WARMSTART_PER_STEP_DEFAULT,
    BUFFER_MPC_DEFAULT, SHELL_WIDTH_DEFAULT, CHUNK_SIZE_FULL,
    cheap_cosmo, extract_cube_general_numpy, wrap_idx_np, _compute_ghost_phi,
)


def run_chunk_ablation(ix, iy, tag, buffer_mpc=BUFFER_MPC_DEFAULT, n_p=N_P, iz=0,
                       shell_width=SHELL_WIDTH_DEFAULT, use_ghosts=True,
                       warmstart_step0=WARMSTART_STEP0_DEFAULT,
                       warmstart_per_step=WARMSTART_PER_STEP_DEFAULT, force=False):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_ablation_{tag}.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}) [{tag}]: already cached at {out_path}")
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    z_near = float(r_to_z(r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}) [{tag}]: a_end={a_end:.6f}, use_ghosts={use_ghosts}, "
         f"shell_width={shell_width} ===")

    buf_cells = int(round(buffer_mpc / DX))
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])

    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full_flat.shape[0]
    print(f"    ... IC extraction {time.time()-t0:.1f}s, n_part_local={n_part_local}")

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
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

    history = [{"a": A_INI, "pos": onp.asarray(x)}]
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        if use_ghosts:
            phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                              n_part_full, RES_SUPER, BOXSIZE_SUPER, CHUNK_SIZE_FULL)
            ghosts = {
                "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
            }
        else:
            # PERIODIC self-image ghosts: same open-BC Laplacian machinery, but the boundary value
            # supplied is this chunk's OWN opposite face (as if the local box were periodic) --
            # isolates the open-BC-operator/inflow-BC channel from the ghost-VALUE channel.
            ghosts = {
                "x_lo": phi[-1, :, :], "x_hi": phi[0, :, :],
                "y_lo": phi[:, -1, :], "y_hi": phi[:, 0, :],
                "z_lo": phi[:, :, -1], "z_hi": phi[:, :, 0],
            }

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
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
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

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

        x, pi = x1, pi1
        history.append({"a": float(schedule["all_a"][n + 1]), "pos": onp.asarray(x)})

    print(f"    ... dynamics {time.time()-t1:.1f}s (N_P={n_p}), final a={history[-1]['a']}")

    sel = select_lightcone_shell(history, comoving_dist, observer_pos=onp.zeros(3),
                                 global_offset=global_offset)
    pos_global, z_cross, crossed = sel["pos_global"], sel["z_cross"], sel["crossed"]

    onp.savez_compressed(
        out_path,
        pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        use_ghosts=use_ghosts, shell_width=shell_width,
        n_p=n_p, wall_time_s=time.time() - t0,
    )
    print(f"    ... saved to {out_path}")
    return out_path


if __name__ == "__main__":
    ix, iy, tag = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    use_ghosts = sys.argv[4].lower() != "false" if len(sys.argv) > 4 else True
    shell_width = int(sys.argv[5]) if len(sys.argv) > 5 else SHELL_WIDTH_DEFAULT
    run_chunk_ablation(ix, iy, tag, use_ghosts=use_ghosts, shell_width=shell_width, force=True)
    print("DONE")
