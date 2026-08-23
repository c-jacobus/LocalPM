"""Decisive follow-up to diagnose_ghost_ringing_hires.py: that test found the ghost mesh
RESOLUTION (512 vs 256) does NOT explain the ringing (near-identical, both clean, when rendering
the RAW FINAL-TIME position). But the real assembled pipeline never uses the raw final-time
position -- it uses the ONION-SHELL-SELECTED position (each particle's own interpolated state at
its individual crossing epoch a_cross <= a_end, generally EARLIER than a_end for most particles).
This script captures the FULL per-step history for chunk (ix=1, iy=0) at the actual production
resolution (RES_SUB_CORE=256, ghost res=512) and renders BOTH the raw final-time state AND the
true onion-shell-selected state at the same z=[0,40] slice, to test directly whether SELECTION
(picking an earlier, less-relaxed snapshot per particle) -- not the ghost mechanism -- is what
reintroduces the ringing.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_run_chunk_buffered import cheap_cosmo, extract_cube_general_numpy, _compute_ghost_phi
from lightcone_geometry import build_lightcone_geometry
from lightcone_selection import select_lightcone_shell

BOXSIZE_SUPER = 4000.0
RES_SUPER = 1024
RES_SUB_CORE = 256
DX = BOXSIZE_SUPER / RES_SUPER
BOXSIZE_CHUNK = 1000.0
BUFFER_MPC = 150.0
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
A_INI = 1.0 / (1.0 + 49.0)
RES_GHOST = 512
DX_GHOST = BOXSIZE_SUPER / RES_GHOST

FINE_IC_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone4_cache_res256/superbox_ic_res1024_box4000_seed0.npz"
GHOST512_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone4_cache_res256/superbox_ghost_ic_res512_from1024_box4000_seed0.npz"


def fine_to_ghost(fine_idx_arr):
    factor = RES_SUPER // RES_GHOST
    return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % RES_GHOST)


def run(ix=1, iy=0, iz=0):
    t0 = time.time()
    with onp.load(FINE_IC_PATH) as d:
        q_grid, gp_grid, gm_grid = d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]
    print(f"    ... loaded fine IC in {time.time()-t0:.1f}s")

    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = ix * RES_SUB_CORE - buf_cells, (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = iy * RES_SUB_CORE - buf_cells, (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = iz * RES_SUB_CORE - buf_cells, (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([lo_x * DX, lo_y * DX, lo_z * DX])

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]
    del q_grid, gp_grid, gm_grid

    with onp.load(GHOST512_PATH) as d:
        q_ghost_grid = d["q_grid_ghost"]; gp_ghost_grid = d["grad_phi_ini_grid_ghost"]
        gm_ghost_grid = d["grad_inv_mu2_grid_ghost"]
    q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (RES_GHOST ** 3) // 64)
    del q_ghost_grid, gp_ghost_grid, gm_ghost_grid

    idx_x = fine_to_ghost(onp.arange(lo_x, hi_x))
    idx_y = fine_to_ghost(onp.arange(lo_y, hi_y))
    idx_z = fine_to_ghost(onp.arange(lo_z, hi_z))
    idx_x_lo = int(fine_to_ghost(onp.array([(lo_x - 1) % RES_SUPER]))[0])
    idx_x_hi = int(fine_to_ghost(onp.array([hi_x % RES_SUPER]))[0])
    idx_y_lo = int(fine_to_ghost(onp.array([(lo_y - 1) % RES_SUPER]))[0])
    idx_y_hi = int(fine_to_ghost(onp.array([hi_y % RES_SUPER]))[0])
    idx_z_lo = int(fine_to_ghost(onp.array([(lo_z - 1) % RES_SUPER]))[0])
    idx_z_hi = int(fine_to_ghost(onp.array([hi_z % RES_SUPER]))[0])

    cosmo = cheap_cosmo()
    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]
    z_near = float(r_to_z(r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"    ... a_end={a_end:.6f}")

    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    phi_prev = phi

    shell_width = 1
    shell_lo = shell_width * DX
    shell_hi = (res_local - shell_width) * DX
    in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    history = [{"a": A_INI, "pos": onp.asarray(x)}]
    t1 = time.time()
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          n_part_full_ghost, RES_GHOST, BOXSIZE_SUPER, chunk_size_full)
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
        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        a_new = float(schedule["all_a"][n + 1])
        D_new = float(schedule["all_D"][n + 1])
        E_new = forcesplit.growth_E(cosmo, a_new)
        dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda") / cosmo.Dplusda(a_new))
        x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, gp_local, gm_local)
        pi_2lpt_local_new = gp_local + dEdD_new * gm_local
        x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
        pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
        x, pi = x1, pi1

        history.append({"a": float(schedule["all_a"][n + 1]), "pos": onp.asarray(x)})

    print(f"    ... dynamics {time.time()-t1:.1f}s")

    raw_final_local = onp.asarray(x)  # LOCAL coords, no onion-shell selection

    sel = select_lightcone_shell(history, comoving_dist, observer_pos=onp.zeros(3),
                                 global_offset=global_offset)
    pos_global_sel, crossed = sel["pos_global"], sel["crossed"]
    a_cross = sel["a_cross"]
    print(f"    ... frac_crossed={float(crossed.mean()):.6f}, "
         f"a_cross stats: min={a_cross.min():.4f} max={a_cross.max():.4f} mean={a_cross[crossed].mean():.4f} "
         f"(a_end={a_end:.4f})")

    pos_sel_local = pos_global_sel - global_offset[None, :]

    return raw_final_local, pos_sel_local, crossed, res_local, boxsize_local, buf_cells


def render_slice(pos_local, res_local, boxsize_local, buf_cells, z_lo_offset=0.0, z_hi_offset=40.0):
    dx_local = boxsize_local / res_local
    n_part_local = pos_local.shape[0]
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, jnp.asarray(pos_local), n_part_local, res_local, boxsize_local,
                    dtype_num=64, worder=4)
    delta = onp.asarray(delta)
    buf_mpc = buf_cells * dx_local
    z_lo, z_hi = buf_mpc + z_lo_offset, buf_mpc + z_hi_offset
    iz0 = int(round(z_lo / dx_local)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / dx_local)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    raw_final, pos_sel, crossed, res_local, boxsize_local, buf_cells = run()

    slab_raw_edge = render_slice(raw_final, res_local, boxsize_local, buf_cells, 0.0, 40.0)
    slab_sel_edge = render_slice(pos_sel[crossed], res_local, boxsize_local, buf_cells, 0.0, 40.0)
    slab_raw_safe = render_slice(raw_final, res_local, boxsize_local, buf_cells, 440.0, 480.0)
    slab_sel_safe = render_slice(pos_sel[crossed], res_local, boxsize_local, buf_cells, 440.0, 480.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/selection_ringing_test.npz",
             slab_raw_edge=slab_raw_edge, slab_sel_edge=slab_sel_edge,
             slab_raw_safe=slab_raw_safe, slab_sel_safe=slab_sel_safe)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(2, 2, figsize=(14, 14))
    for ax, slab, title in zip(axes.flat,
                               [slab_raw_edge, slab_sel_edge, slab_raw_safe, slab_sel_safe],
                               ["RAW final state, z=[0,40]", "ONION-SHELL selected, z=[0,40]",
                                "RAW final state, z=[440,480]", "ONION-SHELL selected, z=[440,480]"]):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
        ax.set_title(title)
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/selection_ringing_test.png", dpi=140)
    print("saved")
    print("DONE")
