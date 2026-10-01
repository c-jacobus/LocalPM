"""Per-chunk buffer/2LPT-ghost/inflow-BC dynamics for the CENTER-OBSERVER 4x4x1 Gpc/h lightcone
(see `lightcone_center_extract.py`'s module docstring for the geometry). A near-copy of the
validated, speed-optimized `lightcone_run_chunk_fast.py` (warmstart_step0=1000, warmstart_per_step
=0, JAX-ported selection, jitted gather+kick+drift -- all independently verified there), with THREE
changes: (1) reads the new center-observer super-box IC/grid constants from
`lightcone_center_extract` instead of `lightcone_extract`; (2) uses the GENERAL near/far-corner
distance (`chunk_near_far_dist`) instead of the corner-observer-only `core_offset`/`+BOXSIZE_CHUNK`
shortcut, since a chunk's nearest/farthest point from a CENTERED observer depends on which side of
the observer it sits on, per axis; (3) passes `observer_pos=OBSERVER_POS` (the volume's own center,
not the origin) to `select_lightcone_shell_jax`. Everything else (buffer=150 Mpc/h default, particle
-inflow BC shell_width=1, N_P=16, the open-boundary field solver, the ghost computation) is reused
unmodified from `lightcone_run_chunk_buffered.py`.
"""
import functools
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
from lightcone_selection_jax import select_lightcone_shell_jax
from lightcone_center_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUB_CORE,
    OFFSET, DX, A_INI, CACHE_DIR, OBSERVER_POS, chunk_near_far_dist,
)
from lightcone_run_chunk_buffered import (
    BOXSIZE_CHUNK, N_P, CS, WARMSTART_STEP0_DEFAULT, WARMSTART_PER_STEP_DEFAULT,
    BUFFER_MPC_DEFAULT, SHELL_WIDTH_DEFAULT, cheap_cosmo, extract_cube_general_numpy, wrap_idx_np,
    _compute_ghost_phi,
)

# TAU tied to THIS layout's own logical tiling extent (4000, not the 5x5x1 build's 5000) -- see
# lightcone_run_chunk_buffered.py's own comment on why this must track BOXSIZE_SUPER_PHYSICAL, not
# the padded BOXSIZE_SUPER.
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)

CHUNK_SIZE_FULL = (RES_SUPER ** 3) // 64   # 564^3 = 64 * 141^3 -- divides evenly

WARMSTART_PER_STEP_FAST = 0     # verified equal-severity to 3000, see lightcone_run_chunk_fast.py
WARMSTART_STEP0_FAST = 1000     # saturated safety margin, see lightcone_run_chunk_fast.py


@functools.partial(jax.jit, static_argnums=(6, 7, 8))
def _gather_kick_drift(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local, n_part_local,
                       boxsize_local):
    acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                              boxsize=boxsize_local, dtype_num=64, worder=2)
                      for ax in range(3)], axis=-1)
    pi1 = alpha_n * pi + beta_n * A_mid
    x1 = x_mid + ddrift2_n * pi1
    return x1, pi1


def run_chunk_center(ix, iy, buffer_mpc=BUFFER_MPC_DEFAULT, n_p=N_P, iz=0,
                     shell_width=SHELL_WIDTH_DEFAULT, force=False,
                     warmstart_step0=WARMSTART_STEP0_FAST,
                     warmstart_per_step=WARMSTART_PER_STEP_FAST, out_tag="center"):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_{out_tag}.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}) [{out_tag}]: already cached at {out_path}")
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    r_min, r_max = chunk_near_far_dist(ix, iy, iz)
    z_near = float(r_to_z(r_min))
    z_far = float(r_to_z(r_max))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}) [center, b={buffer_mpc} Mpc/h]: r_min={r_min:.1f} "
         f"r_max={r_max:.1f} Mpc/h, a_end={a_end:.6f} ===")

    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])

    t_ic0 = time.time()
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
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}")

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

    a_history = [A_INI]
    pos_history = [onp.asarray(x)]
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

        x1, pi1 = _gather_kick_drift(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                     n_part_local, boxsize_local)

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
        a_history.append(float(schedule["all_a"][n + 1]))
        pos_history.append(onp.asarray(x))

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s (N_P={n_p}), final a={a_history[-1]}")

    t_sel0 = time.time()
    a_arr = jnp.asarray(a_history, dtype=jnp.float64)
    pos_arr = jnp.asarray(onp.stack(pos_history, axis=0))

    def comoving_dist_jax(z):
        return jnp.asarray(comoving_dist(onp.asarray(z)))

    sel = select_lightcone_shell_jax(a_arr, pos_arr, comoving_dist_jax,
                                     observer_pos=jnp.asarray(OBSERVER_POS),
                                     global_offset=jnp.asarray(global_offset))
    pos_global = onp.asarray(sel["pos_global"])
    z_cross = onp.asarray(sel["z_cross"])
    crossed = onp.asarray(sel["crossed"])
    t_sel = time.time() - t_sel0
    print(f"    ... selection {t_sel:.1f}s")

    onp.savez_compressed(
        out_path, pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        r_min=r_min, r_max=r_max, z_near=z_near, z_far=z_far, a_end=a_end,
        n_p=n_p, wall_time_s=time.time() - t0,
        t_ic=t_ic, t_dyn=t_dyn, t_sel=t_sel,
        t_excl_ic=t_dyn + t_sel,
    )
    print(f"    ... saved to {out_path}, t_excl_ic={t_dyn+t_sel:.1f}s")
    return out_path


if __name__ == "__main__":
    import sys
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    run_chunk_center(ix, iy, force=True)
    print("DONE")
