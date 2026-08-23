"""Decisive test: does ghost DECOUPLING itself (even mild, factor=2 -- as opposed to relative
DEGREE, already ruled out via 552-vs-276 both showing identical ringing) introduce a defect that
saturates immediately? Every isolated "clean" test so far used NO decoupling; the real pipeline
(where chunk1 rings severely) MUST use decoupling since full resolution is infeasible at
RES_SUPER=1104 (~72GB/array). This builds a SMALLER 4-chunk-row replica (RES_SUB_CORE=128, so the
corresponding super-box is small enough that NO-decoupling ghost fits comfortably on one GPU),
matching chunk1's exact row position (ix=1 of 4) and real a_end=0.732162, comparing NO decoupling
vs factor=2 decoupling directly -- the one comparison never yet made.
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

from buffer_width_test import apply_laplacian_open_xyz, COSMO_KWARGS, SEED
from lightcone_run_chunk_buffered import extract_cube_general_numpy, _compute_ghost_phi

RES_SUB_CORE = 128
N_CHUNKS_PER_AXIS = 4
DX = 3.90625
OFFSET = 40
BUF_CELLS = int(round(150.0 / DX))  # 38
assert OFFSET > BUF_CELLS
RES_SUPER = N_CHUNKS_PER_AXIS * RES_SUB_CORE + 2 * OFFSET   # 592
BOXSIZE_SUPER = RES_SUPER * DX
CS = 1.0
# TAU pinned to the REAL production's own physical scale (4000 Mpc/h tiling extent), not this
# smaller test's own super-box size -- matches lightcone4_run_chunk.py's own convention exactly.
K_F_SUPER_REF = 2 * onp.pi / 4000.0
TAU = hyperbolic.critical_damping(CS, K_F_SUPER_REF)
A_INI = 1.0 / (1.0 + 49.0)
N_P = 16
A_END = 0.732162  # chunk1's own real a_end


def build_super_box():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_grid = onp.asarray(dj.q)
    grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
    grad_phi_ini_grid = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid = onp.asarray(grad_inv_mu2_grid)
    if q_grid.ndim == 2:
        q_grid = q_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_phi_ini_grid = grad_phi_ini_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    print(f"    ... built super-box res={RES_SUPER} in {time.time()-t0:.1f}s")
    return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def _block_average(grid, factor):
    n = grid.shape[0]
    assert n % factor == 0
    nc = n // factor
    g = grid.reshape(nc, factor, nc, factor, nc, factor, grid.shape[-1])
    return g.mean(axis=(1, 3, 5))


def run_chunk(cosmo, q_grid, gp_grid, gm_grid, res_ghost, ix=1, iy=0, iz=0):
    t0 = time.time()
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - BUF_CELLS, OFFSET + (ix + 1) * RES_SUB_CORE + BUF_CELLS
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - BUF_CELLS, OFFSET + (iy + 1) * RES_SUB_CORE + BUF_CELLS
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - BUF_CELLS, OFFSET + (iz + 1) * RES_SUB_CORE + BUF_CELLS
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

    factor = RES_SUPER // res_ghost
    if factor == 1:
        q_ghost, gp_ghost, gm_ghost = q_grid, gp_grid, gm_grid
    else:
        q_ghost = _block_average(q_grid, factor)
        gp_ghost = _block_average(gp_grid, factor)
        gm_ghost = _block_average(gm_grid, factor)
    q_full_flat = jnp.asarray(q_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (res_ghost ** 3) // 64)
    if factor != 1:
        del q_ghost, gp_ghost, gm_ghost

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


def render_slice(pos, res_local, boxsize_local, z_lo=440.0 * (RES_SUB_CORE / 256.0), z_hi=None):
    dx = boxsize_local / res_local
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, jnp.asarray(pos), n_part, res_local, boxsize_local, dtype_num=64, worder=4))
    buf_mpc = BUF_CELLS * dx
    z_hi = z_lo + 40.0 * (RES_SUB_CORE / 256.0) if z_hi is None else z_hi
    iz0 = int(round((buf_mpc + z_lo) / dx)); iz1 = max(iz0 + 1, int(onp.ceil((buf_mpc + z_hi) / dx)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    t0 = time.time()
    cosmo, q_grid, gp_grid, gm_grid = build_super_box()
    print(f"setup: {time.time()-t0:.1f}s, RES_SUPER={RES_SUPER}, BOXSIZE_SUPER={BOXSIZE_SUPER}")

    print("=== chunk1-like, res_ghost=592 (NO decoupling) ===")
    pos_nd, res_local, boxsize_local = run_chunk(cosmo, q_grid, gp_grid, gm_grid, res_ghost=RES_SUPER)
    slab_nd = render_slice(pos_nd, res_local, boxsize_local)

    print("=== chunk1-like, res_ghost=296 (factor=2 decoupling) ===")
    pos_d2, _, _ = run_chunk(cosmo, q_grid, gp_grid, gm_grid, res_ghost=RES_SUPER // 2)
    slab_d2 = render_slice(pos_d2, res_local, boxsize_local)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/decoupling_4chunk_small.npz",
             slab_nd=slab_nd, slab_d2=slab_d2)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_nd.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("chunk1-like, NO decoupling")
    axes[1].imshow(slab_d2.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("chunk1-like, factor=2 decoupling")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/decoupling_4chunk_small.png", dpi=140)
    print("saved")
    print("DONE")
