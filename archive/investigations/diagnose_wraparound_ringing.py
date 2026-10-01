"""Isolates the one remaining untested variable: periodic WRAPAROUND in the buffer extraction
(chunk3 sits at ix=3 of 4 in x -- its buffer wraps past the super-box's high x edge -- AND at
iy=iz=0 -- its buffer wraps past the low y/z edge too, 3 of 6 faces wrapping). Every "clean" test
so far (diagnose_finedx_open_boundary.py, diagnose_open_boundary_ringing.py,
diagnose_propagation_no_lightcone.py) used a CENTERED chunk extraction with NO wraparound at all.
Every "ringing" test (diagnose_ghost_ringing_hires.py chunk1, diagnose_ghost_ringing_chunk3.py
chunk3) used chunk positions that DO wrap -- and used the lightcone-specific JIT-wrapped
`_compute_ghost_phi` + `jax.lax.scan` substep implementation.

This test reproduces chunk3's EXACT position/wraparound (ix=3,iy=0,iz=0 in the same 4x1x1 layout,
same decoupled res_ghost=512 ghost -- already proven insensitive to decoupling degree via direct
A/B), but replaces the JIT-wrapped ghost computation and the jax.lax.scan substep loop with PLAIN
EAGER Python equivalents (byte-for-byte the same math, matching buffer_width_test.py's own
established style). If ringing persists here, wraparound itself (not JIT/scan) is implicated. If
it disappears, the JIT/scan/chunk_size machinery (or its interaction with wraparound) is
implicated instead.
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
from lightcone_run_chunk_buffered import cheap_cosmo, extract_cube_general_numpy
from lightcone4_extract import _block_average
from lightcone_geometry import build_lightcone_geometry
import diagnose_ghost_ringing_hires as t

RES_GHOST = 512


def _compute_ghost_phi_eager(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                             n_part_full, res_super, boxsize_super, chunk_size_full):
    """Plain eager equivalent of lightcone_run_chunk_buffered._compute_ghost_phi -- same formula,
    NOT jax.jit-wrapped."""
    x_2lpt_full = q_full_flat + D_mid * gp_full_flat + E_mid * gm_full_flat
    mesh0_super = jnp.zeros((res_super,) * 3, dtype=jnp.float64)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                              dtype_num=64, worder=2, chunk_size=chunk_size_full)
    return driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)


def run_variant_eager(ix, iy, iz):
    t0 = time.time()
    with onp.load(t.FINE_IC_PATH) as d:
        q_grid, gp_grid, gm_grid = d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]
    print(f"    ... loaded fine IC in {time.time()-t0:.1f}s")

    buf_cells = int(round(t.BUFFER_MPC / t.DX))
    lo_x, hi_x = ix * t.RES_SUB_CORE - buf_cells, (ix + 1) * t.RES_SUB_CORE + buf_cells
    lo_y, hi_y = iy * t.RES_SUB_CORE - buf_cells, (iy + 1) * t.RES_SUB_CORE + buf_cells
    lo_z, hi_z = iz * t.RES_SUB_CORE - buf_cells, (iz + 1) * t.RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * t.DX
    print(f"    ... lo/hi_x=({lo_x},{hi_x}) lo/hi_y=({lo_y},{hi_y}) lo/hi_z=({lo_z},{hi_z}) "
          f"RES_SUPER={t.RES_SUPER} -> wraps: x={hi_x > t.RES_SUPER or lo_x < 0}, "
          f"y={hi_y > t.RES_SUPER or lo_y < 0}, z={hi_z > t.RES_SUPER or lo_z < 0}")

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, t.RES_SUPER, t.DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    with onp.load(t.GHOST512_PATH) as d:
        q_ghost_grid = d["q_grid_ghost"]; gp_ghost_grid = d["grad_phi_ini_grid_ghost"]
        gm_ghost_grid = d["grad_inv_mu2_grid_ghost"]
    q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (RES_GHOST ** 3) // 64)
    del q_grid, gp_grid, gm_grid, q_ghost_grid, gp_ghost_grid, gm_ghost_grid

    def fine_to_ghost(fine_idx_arr):
        factor = t.RES_SUPER // RES_GHOST
        return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % RES_GHOST)

    idx_x = fine_to_ghost(onp.arange(lo_x, hi_x))
    idx_y = fine_to_ghost(onp.arange(lo_y, hi_y))
    idx_z = fine_to_ghost(onp.arange(lo_z, hi_z))
    idx_x_lo = int(fine_to_ghost(onp.array([(lo_x - 1) % t.RES_SUPER]))[0])
    idx_x_hi = int(fine_to_ghost(onp.array([hi_x % t.RES_SUPER]))[0])
    idx_y_lo = int(fine_to_ghost(onp.array([(lo_y - 1) % t.RES_SUPER]))[0])
    idx_y_hi = int(fine_to_ghost(onp.array([hi_y % t.RES_SUPER]))[0])
    idx_z_lo = int(fine_to_ghost(onp.array([(lo_z - 1) % t.RES_SUPER]))[0])
    idx_z_hi = int(fine_to_ghost(onp.array([hi_z % t.RES_SUPER]))[0])

    cosmo = cheap_cosmo()
    core_offset = onp.array([ix * t.BOXSIZE_CHUNK, iy * t.BOXSIZE_CHUNK, iz * t.BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    geo = build_lightcone_geometry()
    z_near = float(geo["r_to_z"](r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"    ... a_end={a_end:.6f}")

    schedule = driver.bullfrog_schedule(cosmo, t.A_INI, a_end, t.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, t.A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    phi_prev = phi

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(t.DX, t.CS, safety=0.9))

    t1 = time.time()
    for n in range(t.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        phi_2lpt_full = _compute_ghost_phi_eager(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                                 n_part_full_ghost, RES_GHOST, t.BOXSIZE_SUPER,
                                                 chunk_size_full)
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
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = apply_laplacian_open_xyz(phi, t.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * t.TAU * deta_n_val) * phi_prev
                  + t.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * t.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, t.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    print(f"    ... eager: dynamics {time.time()-t1:.1f}s, total {time.time()-t0:.1f}s")
    return onp.asarray(x), res_local, boxsize_local, buf_cells


if __name__ == "__main__":
    print("=== chunk3 (ix=3,iy=0,iz=0) -- PLAIN EAGER loops, no JIT ghost fn, no jax.lax.scan ===")
    pos, res_local, boxsize_local, buf_cells = run_variant_eager(ix=3, iy=0, iz=0)

    slab_edge = t.render_slice(pos, res_local, boxsize_local, buf_cells, 0.0, 40.0)
    slab_safe = t.render_slice(pos, res_local, boxsize_local, buf_cells, 440.0, 480.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_test.npz",
             slab_edge=slab_edge, slab_safe=slab_safe)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_edge.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("chunk3 eager, z=[0,40]")
    axes[1].imshow(slab_safe.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("chunk3 eager, z=[440,480]")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/wraparound_test.png", dpi=140)
    print("saved")
    print("DONE")
