"""Decisive test: with EVERY architecture-level candidate ruled out (wraparound fixed, ghost-index
rounding fixed, decoupling degree/presence ruled out at both RES_SUB_CORE=128 and 256, a_end
resonance ruled out, TAU matched, raw 2LPT/FFT field clean at RES_SUPER=1104 with no artifact) --
is chunk1's severe ringing a SEED-SPECIFIC coincidence (a rare density-mode alignment unique to
seed=0 at this exact resolution) rather than a systematic architecture defect? Builds a FRESH
RES_SUPER=1104/BOXSIZE_SUPER=4312.5 IC at SEED=1 (same everything else: OFFSET=40, chunk1's exact
bounds/a_end=0.732162/N_P=16, factor=2 decoupling matching production exactly) and checks whether
the SAME kind of dense grid-aligned ringing appears.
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

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz, COSMO_KWARGS
from lightcone_run_chunk_buffered import extract_cube_general_numpy, _compute_ghost_phi
from lightcone4_extract import (
    BOXSIZE_SUPER, BOXSIZE_SUPER_PHYSICAL, RES_SUPER, RES_SUPER_GHOST, RES_SUB_CORE, OFFSET, DX,
    A_INI, _block_average,
)

SEED_NEW = 1
BOXSIZE_CHUNK = 1000.0
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
BUFFER_MPC = 150.0
A_END = 0.732162  # chunk1's own real a_end


def build_super_box_seed(seed):
    t0 = time.time()
    with jax.default_device(jax.devices("cpu")[0]):
        dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
        dj = (dj.with_timetables()
                .with_linear_ps(transfer_function="Eisenstein-Hu")
                .with_ics(white_noise_space="real", seed=seed, convert_to_numpy=True)
                .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
        cosmo = dj.cosmo
        q_grid = onp.asarray(dj.q)
        gp_grid, gm_grid = forcesplit.extract_kernels(dj._lpt.psi)
        gp_grid = onp.asarray(gp_grid); gm_grid = onp.asarray(gm_grid)
        if q_grid.ndim == 2:
            q_grid = q_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
            gp_grid = gp_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
            gm_grid = gm_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    print(f"    ... built super-box res={RES_SUPER} seed={seed} in {time.time()-t0:.1f}s")
    return cosmo, q_grid, gp_grid, gm_grid


def run_chunk1(cosmo, q_grid, gp_grid, gm_grid, ix=1, iy=0, iz=0):
    t0 = time.time()
    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    print(f"    ... bounds x=[{lo_x},{hi_x}) y=[{lo_y},{hi_y}) z=[{lo_z},{hi_z}) "
         f"wraps: x={hi_x >= RES_SUPER or lo_x < 1}, y={hi_y >= RES_SUPER or lo_y < 1}, "
         f"z={hi_z >= RES_SUPER or lo_z < 1}")

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    factor = RES_SUPER // RES_SUPER_GHOST
    q_ghost = _block_average(q_grid, factor)
    gp_ghost = _block_average(gp_grid, factor)
    gm_ghost = _block_average(gm_grid, factor)
    q_full_flat = jnp.asarray(q_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (RES_SUPER_GHOST ** 3) // 64)
    del q_ghost, gp_ghost, gm_ghost

    def fine_to_ghost(fine_idx_arr):
        return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % RES_SUPER_GHOST)

    idx_x = fine_to_ghost(onp.arange(lo_x, hi_x))
    idx_y = fine_to_ghost(onp.arange(lo_y, hi_y))
    idx_z = fine_to_ghost(onp.arange(lo_z, hi_z))
    idx_x_lo = int(fine_to_ghost(onp.array([(lo_x - 1) % RES_SUPER]))[0])
    idx_x_hi = int(fine_to_ghost(onp.array([hi_x % RES_SUPER]))[0])
    idx_y_lo = int(fine_to_ghost(onp.array([(lo_y - 1) % RES_SUPER]))[0])
    idx_y_hi = int(fine_to_ghost(onp.array([hi_y % RES_SUPER]))[0])
    idx_z_lo = int(fine_to_ghost(onp.array([(lo_z - 1) % RES_SUPER]))[0])
    idx_z_hi = int(fine_to_ghost(onp.array([hi_z % RES_SUPER]))[0])

    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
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
                                          n_part_full_ghost, RES_SUPER_GHOST, BOXSIZE_SUPER, chunk_size_full)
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

    print(f"    ... dynamics {time.time()-t1:.1f}s, total {time.time()-t0:.1f}s")
    return onp.asarray(x), res_local, boxsize_local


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
    cosmo, q_grid, gp_grid, gm_grid = build_super_box_seed(SEED_NEW)
    print(f"setup: {time.time()-t0:.1f}s")

    print(f"=== chunk1, SEED={SEED_NEW}, factor=2 decoupling (matching production exactly) ===")
    pos, res_local, boxsize_local = run_chunk1(cosmo, q_grid, gp_grid, gm_grid)
    slab = render_slice(pos, res_local, boxsize_local)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/seed_dependence.npz",
             slab=slab)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    ax.set_title(f"chunk1-like, SEED={SEED_NEW}, factor=2 decoupling")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/seed_dependence.png", dpi=140)
    print("saved")
    print("DONE")
