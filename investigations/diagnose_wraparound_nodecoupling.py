"""Last untested combination: WRAPAROUND extraction + NO ghost decoupling (ghost mesh resolution
== local mesh resolution exactly, no block-averaging at all). Every "clean" test so far (finedx,
open_boundary_ringing) had NO wraparound AND NO decoupling. Every "ringing" test
(diagnose_wraparound_ringing.py, diagnose_ghost_ringing_hires/chunk3) had wraparound WITH some
degree of decoupling (factor=2 or 4). The res_ghost=512-vs-256 A/B only compared two DIFFERENT
decoupling degrees, never "decoupling vs none" -- this fills that gap, at a smaller scale
(RES_SUPER=512, matching diagnose_finedx_open_boundary.py's own memory-feasible config) where
ghost==local resolution is affordable, using a 2-chunk-per-row layout so chunk index 1 wraps its
buffer at the high x edge (and low y/z, mirroring chunk3's own triple-wrap pattern) exactly like
the real production case, but with NO decoupling at all.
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

import buffer_width_test as bwt
from lightcone_run_chunk_buffered import extract_cube_general_numpy

BOXSIZE_SUPER = 2000.0
RES_SUPER = 512   # DX = 3.90625, matches production local dx exactly
DX = BOXSIZE_SUPER / RES_SUPER
RES_SUB_CORE = 256
BUFFER_MPC = 150.0
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
A_INI = 1.0 / (1.0 + 49.0)
N_P = 16
A_END = 0.404447  # chunk3's own real a_end -- the most dramatic ringing case


def build_super_box():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=bwt.SEED, convert_to_numpy=True)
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


def run_wrapping_chunk(cosmo, q_grid, gp_grid, gm_grid, ix, iy, iz):
    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = ix * RES_SUB_CORE - buf_cells, (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = iy * RES_SUB_CORE - buf_cells, (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = iz * RES_SUB_CORE - buf_cells, (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    print(f"    ... lo/hi_x=({lo_x},{hi_x}) lo/hi_y=({lo_y},{hi_y}) lo/hi_z=({lo_z},{hi_z}) "
          f"wraps: x={hi_x > RES_SUPER or lo_x < 0}, y={hi_y > RES_SUPER or lo_y < 0}, "
          f"z={hi_z > RES_SUPER or lo_z < 0}")

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    q_full = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full.shape[0]
    chunk_size_full = max(1, n_part_full // 64)

    dtype = jnp.float64
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    t1 = time.time()
    for n in range(N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        x_2lpt_full = q_full + D_mid * gp_full + E_mid * gm_full
        mesh0_super = jnp.zeros((RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RES_SUPER, BOXSIZE_SUPER,
                                  dtype_num=64, worder=2, chunk_size=chunk_size_full)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER)
        # Build wraparound-safe ghost face slices via explicit modular index arrays (mirrors
        # lightcone_run_chunk_buffered's own idx_x/idx_y/idx_z convention, at factor=1 i.e. no
        # ghost/local resolution mismatch at all).
        idx_x = onp.arange(lo_x, hi_x) % RES_SUPER
        idx_y = onp.arange(lo_y, hi_y) % RES_SUPER
        idx_z = onp.arange(lo_z, hi_z) % RES_SUPER
        idx_x_lo = int((lo_x - 1) % RES_SUPER)
        idx_x_hi = int(hi_x % RES_SUPER)
        idx_y_lo = int((lo_y - 1) % RES_SUPER)
        idx_y_hi = int(hi_y % RES_SUPER)
        idx_z_lo = int((lo_z - 1) % RES_SUPER)
        idx_z_hi = int(hi_z % RES_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        m_n_val = max(4, int(round(d_etas[n] / deta_max)))
        deta_n_val = d_etas[n] / m_n_val
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, DX, ghosts)
            num = 2.0 * phi - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res)
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    print(f"    ... dynamics {time.time()-t1:.1f}s")
    return onp.asarray(x), res_local, boxsize_local, buf_cells


def render_slice(pos, res_local, boxsize_local, buf_cells, z_lo=0.0, z_hi=40.0):
    dx = boxsize_local / res_local
    n_part = pos.shape[0]
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, jnp.asarray(pos), n_part, res_local, boxsize_local, dtype_num=64, worder=4))
    buf_mpc = buf_cells * dx
    iz0 = int(round((buf_mpc + z_lo) / dx)); iz1 = max(iz0 + 1, int(onp.ceil((buf_mpc + z_hi) / dx)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    t0 = time.time()
    cosmo, q_grid, gp_grid, gm_grid = build_super_box()
    print(f"setup: {time.time()-t0:.1f}s")

    print("=== wrapping chunk (ix=1 of 2 in x, iy=iz=0 -- wraps x-hi, y-lo, z-lo like chunk3) ===")
    pos, res_local, boxsize_local, buf_cells = run_wrapping_chunk(cosmo, q_grid, gp_grid, gm_grid, ix=1, iy=0, iz=0)
    slab_edge = render_slice(pos, res_local, boxsize_local, buf_cells, 0.0, 40.0)
    slab_safe = render_slice(pos, res_local, boxsize_local, buf_cells, 440.0, 480.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_nodecoupling.npz",
             slab_edge=slab_edge, slab_safe=slab_safe)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_edge.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("wrapping chunk, NO decoupling, z=[0,40]")
    axes[1].imshow(slab_safe.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("wrapping chunk, NO decoupling, z=[440,480]")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_nodecoupling.png", dpi=140)
    print("saved")
    print("DONE")
