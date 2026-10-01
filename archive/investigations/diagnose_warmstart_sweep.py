"""Follow-up per user request: is the residual ringing still visible at warmstart_extra=5000 (a
real, but incomplete, fix) because (a) step 0's own relaxation just needs MORE substeps to fully
converge the ONE TRUE boundary-condition-TYPE transition (periodic warm start -> open BC), or
(b) EVERY subsequent step ALSO needs a small settling allowance, because the ghost VALUES
themselves (not the BC type, which stays "open" throughout) jump discontinuously each time
D_mid/E_mid update -- phi is equilibrated to step n's own ghosts, then step n+1 hands it a new,
different set of ghost values with no transition. Sweeps warmstart at step 0 alone (5000, 20000)
against step 0 + a smaller top-up applied at the start of EVERY step (1000, 3000) to separate these
two mechanisms. Loads the IC and builds the ghost mesh ONCE, reused across all configs.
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
from lightcone4_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUB_CORE,
    OFFSET, DX, A_INI, _block_average,
)

BOXSIZE_CHUNK = 1000.0
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
BUFFER_MPC = 150.0


def run_chunk1_with_factor(q_grid, gp_grid, gm_grid, res_ghost, ix=1, iy=0, iz=0,
                           warmstart_step0=0, warmstart_per_step=0,
                           q_full_flat=None, gp_full_flat=None, gm_full_flat=None):
    t0 = time.time()
    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    factor = RES_SUPER // res_ghost
    if q_full_flat is None:
        t1 = time.time()
        q_grid_ghost = _block_average(q_grid, factor)
        gp_grid_ghost = _block_average(gp_grid, factor)
        gm_grid_ghost = _block_average(gm_grid, factor)
        print(f"    ... block-averaged to res_ghost={res_ghost} (factor={factor}) in {time.time()-t1:.1f}s")
        q_full_flat = jnp.asarray(q_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
        gp_full_flat = jnp.asarray(gp_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
        gm_full_flat = jnp.asarray(gm_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
        del q_grid_ghost, gp_grid_ghost, gm_grid_ghost
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (res_ghost ** 3) // 64)

    def fine_to_ghost(fine_idx_arr):
        return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % res_ghost)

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
    z_near = float(geo["r_to_z"](r_min))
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

    buf_cells = int(round(BUFFER_MPC / DX))
    iz0 = buf_cells + int(round(440.0 / DX)); iz1 = buf_cells + int(onp.ceil(480.0 / DX))
    delta_history = []
    phi_history = []

    t2 = time.time()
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
                                          n_part_full_ghost, res_ghost, BOXSIZE_SUPER, chunk_size_full)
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

        # n==0: relax away the ONE TRUE boundary-condition-TYPE transition (periodic FFT warm
        # start -> open BC). n>0: the BC TYPE stays "open" throughout, but the ghost VALUES
        # themselves still jump discontinuously every step (D_mid/E_mid update once per BullFrog
        # step, not continuously) -- phi was equilibrated to step n-1's own ghosts, then handed a
        # new set with no transition. Testing whether this smaller, recurring mismatch also needs
        # its own settling allowance, separate from step 0's one-time BC-type shock.
        extra = warmstart_step0 if n == 0 else warmstart_per_step
        if extra > 0:
            def warm_body(carry, _):
                phi_c, phi_prev_c = carry
                lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
                num = (2.0 * phi_c - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev_c
                      + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
                phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
                return (phi_next, phi_c), None
            (phi, phi_prev), _ = jax.lax.scan(warm_body, (phi, phi_prev), None, length=extra)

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

        delta_history.append(onp.asarray(delta_actual[:, :, iz0:iz1].mean(axis=2)))
        phi_history.append(onp.asarray(phi[:, :, iz0:iz1].mean(axis=2)))
        print(f"    ... step {n+1}/{N_P} done ({time.time()-t2:.1f}s elapsed)")

    print(f"    ... dynamics {time.time()-t2:.1f}s, total {time.time()-t0:.1f}s")
    return onp.asarray(x), res_local, boxsize_local, delta_history, phi_history


def render_slice(pos, res_local, boxsize_local, z_lo=440.0, z_hi=480.0):
    dx = boxsize_local / res_local
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, jnp.asarray(pos), n_part, res_local, boxsize_local, dtype_num=64, worder=4))
    buf_cells = int(round(BUFFER_MPC / DX))
    buf_mpc = buf_cells * dx
    iz0 = int(round((buf_mpc + z_lo) / dx)); iz1 = max(iz0 + 1, int(onp.ceil((buf_mpc + z_hi) / dx)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    t0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    print(f"loaded fine IC in {time.time()-t0:.1f}s")

    # Build the decoupled ghost mesh ONCE, reused across every config below (it does not depend on
    # warmstart_step0/warmstart_per_step at all).
    RES_GHOST = 552
    factor = RES_SUPER // RES_GHOST
    t1 = time.time()
    q_grid_ghost = _block_average(q_grid, factor)
    gp_grid_ghost = _block_average(gp_grid, factor)
    gm_grid_ghost = _block_average(gm_grid, factor)
    print(f"block-averaged to res_ghost={RES_GHOST} in {time.time()-t1:.1f}s")
    q_full_flat = jnp.asarray(q_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid_ghost.reshape(-1, 3), dtype=jnp.float64)
    del q_grid_ghost, gp_grid_ghost, gm_grid_ghost

    configs = [
        ("baseline (0,0)", 0, 0),
        ("step0=5000, per_step=0", 5000, 0),
        ("step0=20000, per_step=0", 20000, 0),
        ("step0=5000, per_step=1000", 5000, 1000),
        ("step0=5000, per_step=3000", 5000, 3000),
    ]

    slabs = {}
    delta_histories = {}
    res_local = boxsize_local = None
    for label, s0, sp in configs:
        print(f"=== chunk1, {label} ===")
        pos, res_local, boxsize_local, delta_h, _ = run_chunk1_with_factor(
            q_grid, gp_grid, gm_grid, res_ghost=RES_GHOST, warmstart_step0=s0, warmstart_per_step=sp,
            q_full_flat=q_full_flat, gp_full_flat=gp_full_flat, gm_full_flat=gm_full_flat)
        slabs[label] = render_slice(pos, res_local, boxsize_local)
        delta_histories[label] = onp.stack(delta_h)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/warmstart_sweep.npz",
             **{f"slab_{i}": v for i, v in enumerate(slabs.values())},
             **{f"delta_h_{i}": v for i, v in enumerate(delta_histories.values())})

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, len(configs), figsize=(7 * len(configs), 7))
    for ax, (label, slab) in zip(axes, slabs.items()):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
        ax.set_title(label, fontsize=10)
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/warmstart_sweep.png", dpi=130)

    # Quantitative severity metric: std of the density slab (real structure + artifact both
    # contribute, but the artifact's own std contribution is what differs across configs since
    # they all share the same underlying realization/dynamics otherwise).
    print("\n=== severity (std of rendered slab) ===")
    for label, slab in slabs.items():
        print(f"{label}: std={onp.std(slab):.4f}")

    print("saved")
    print("DONE")
