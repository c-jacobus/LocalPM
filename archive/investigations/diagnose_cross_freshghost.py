"""Decisive follow-up to diagnose_cross_ablation.py: tests whether the cross artifact survives
when the periodic SELF-IMAGE ghost (use_ghosts=False's own control) is recomputed EVERY SUBSTEP
from the CURRENT phi, instead of once per BullFrog step from a STALE (step-start) phi snapshot.
If the line disappears here, the staleness of the ghost-recompute schedule -- not the specific
ghost VALUES (2LPT vs periodic) and not the inflow-BC/warmstart machinery, both already ruled out
by diagnose_cross_ablation.py's own bothoff/bothoff_nowarm runs -- is the real mechanism."""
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
from lightcone_selection import select_lightcone_shell
from lightcone_geometry import build_lightcone_geometry
from lightcone_extract import (
    build_and_cache_super_box_ic, RES_SUPER, RES_SUB_CORE, OFFSET, DX, A_INI, CACHE_DIR,
)
from lightcone_run_chunk_buffered import (
    BOXSIZE_CHUNK, N_P, CS, TAU, cheap_cosmo, extract_cube_general_numpy,
)


def run_freshghost(ix, iy, n_p=N_P, iz=0, buffer_mpc=150.0, force=False):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_ablation_freshghost.npz"
    if out_path.exists() and not force:
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]
    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    z_near = float(r_to_z(r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}) [freshghost]: a_end={a_end:.6f} ===")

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

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    history = [{"a": A_INI, "pos": onp.asarray(x)}]
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            # FRESH self-image ghosts every substep, from phi_c itself -- the genuine periodic
            # limit, not a step-start snapshot held fixed across the whole scan.
            ghosts_fresh = {
                "x_lo": phi_c[-1, :, :], "x_hi": phi_c[0, :, :],
                "y_lo": phi_c[:, -1, :], "y_hi": phi_c[:, 0, :],
                "z_lo": phi_c[:, :, -1], "z_hi": phi_c[:, :, 0],
            }
            lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts_fresh)
            num = (2.0 * phi_c - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev_c
                  + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            return (phi_next, phi_c), None

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
        history.append({"a": float(schedule["all_a"][n + 1]), "pos": onp.asarray(x)})

    print(f"    ... dynamics {time.time()-t1:.1f}s (N_P={n_p}), final a={history[-1]['a']}")

    sel = select_lightcone_shell(history, comoving_dist, observer_pos=onp.zeros(3),
                                 global_offset=global_offset)
    pos_global, z_cross, crossed = sel["pos_global"], sel["z_cross"], sel["crossed"]

    onp.savez_compressed(
        out_path, pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buf_cells=buf_cells, res_local=res_local,
        n_p=n_p, wall_time_s=time.time() - t0,
    )
    print(f"    ... saved to {out_path}")
    return out_path


if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    run_freshghost(ix, iy, force=True)
    print("DONE")
