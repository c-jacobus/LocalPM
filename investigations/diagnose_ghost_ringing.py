"""Controlled A/B test isolating whether the ghost-resolution DECOUPLING (introduced this session to
fix a GPU memory wall at RES_SUB_CORE=256, see lightcone4_extract.py's own docstring) is the cause
of the ringing artifact the user spotted in the 256^3/chunk run (visible in chunks 1-3, worst near
the observer-facing z=0 boundary, absent from the deep-core z=[440,480] slice).

Uses the ORIGINAL, still-cached RES_SUB_CORE=128/RES_SUPER=512 super-box IC (built BEFORE ghost
decoupling existed, in the very first 4x1x1 diagnostic -- this fine resolution fits GPU memory
directly, no decoupling needed) so this test is cheap and fast, and cleanly isolates the ghost
mechanism from the (unrelated) question of absolute resolution.

Runs chunk (ix=1, iy=0) TWICE, identical in every respect except the ghost channel:
  (A) control: ghost computed at the SAME resolution as local extraction (512, factor=1 -- exactly
      reproducing the pre-decoupling mechanism the original, clean 128-res 4x1x1 test used).
  (B) decoupled: ghost computed at a coarser resolution (256, factor=2 -- the same DECOUPLING
      RATIO used in the 256^3/chunk run, just at a resolution cheap enough to test quickly) via
      block-averaging + nearest-cell lookup, exactly matching lightcone4_run_chunk.py's own
      mechanism.

Renders the RAW final-time particle positions (no onion-shell selection -- already established
earlier this session that onion-shell selection is not the mechanism) at the z=[0,40] slice for
both variants, side by side.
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
from lightcone_run_chunk_buffered import cheap_cosmo, extract_cube_general_numpy, wrap_idx_np, _compute_ghost_phi
from lightcone4_extract import _block_average

BOXSIZE_SUPER = 4000.0
RES_SUPER = 512
RES_SUB_CORE = 128
DX = BOXSIZE_SUPER / RES_SUPER
BOXSIZE_CHUNK = 1000.0
BUFFER_MPC = 150.0
N_P = 16
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
A_INI = 1.0 / (1.0 + 49.0)

IC_PATH = "/pscratch/sd/c/cjacobus/hyppm_runs/lightcone4_cache/superbox_ic_res512_box4000_seed0.npz"


def run_variant(ghost_factor, ix=1, iy=0, iz=0):
    """ghost_factor=1: ghost at full RES_SUPER resolution (control, no decoupling).
    ghost_factor=2 (or more): ghost block-averaged down by this factor (decoupled, matches
    lightcone4_run_chunk.py's own mechanism)."""
    t0 = time.time()
    with onp.load(IC_PATH) as d:
        q_grid, gp_grid, gm_grid = d["q_grid"], d["grad_phi_ini_grid"], d["grad_inv_mu2_grid"]
    print(f"    ... loaded fine IC in {time.time()-t0:.1f}s")

    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = ix * RES_SUB_CORE - buf_cells, (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = iy * RES_SUB_CORE - buf_cells, (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = iz * RES_SUB_CORE - buf_cells, (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    res_ghost = RES_SUPER // ghost_factor
    dx_ghost = BOXSIZE_SUPER / res_ghost
    if ghost_factor == 1:
        q_ghost_grid, gp_ghost_grid, gm_ghost_grid = q_grid, gp_grid, gm_grid
    else:
        q_ghost_grid = _block_average(q_grid, ghost_factor)
        gp_ghost_grid = _block_average(gp_grid, ghost_factor)
        gm_ghost_grid = _block_average(gm_grid, ghost_factor)
    q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (res_ghost ** 3) // 64)

    def fine_to_ghost(fine_idx_arr):
        phys = onp.asarray(fine_idx_arr) * DX
        return jnp.asarray((onp.round(phys / dx_ghost).astype(onp.int64)) % res_ghost)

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
    from lightcone_geometry import build_lightcone_geometry
    geo = build_lightcone_geometry()
    z_near = float(geo["r_to_z"](r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))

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

    print(f"    ... ghost_factor={ghost_factor}: dynamics {time.time()-t1:.1f}s, total {time.time()-t0:.1f}s")
    return onp.asarray(x), res_local, boxsize_local, buf_cells


def render_slice(pos_local, res_local, boxsize_local, buf_cells):
    dx_local = boxsize_local / res_local
    n_part_local = pos_local.shape[0]
    ngrid_out = res_local
    mesh0 = jnp.zeros((ngrid_out,) * 3, dtype=jnp.float64)
    delta = scatter(mesh0, jnp.asarray(pos_local), n_part_local, ngrid_out, boxsize_local,
                    dtype_num=64, worder=4)
    delta = onp.asarray(delta)
    buf_mpc = buf_cells * dx_local
    z_lo, z_hi = buf_mpc + 0.0, buf_mpc + 40.0
    iz0 = int(round(z_lo / dx_local)); iz1 = max(iz0 + 1, int(onp.ceil(z_hi / dx_local)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    print("=== control: ghost_factor=1 (no decoupling, matches original clean 4x1x1 run) ===")
    pos_a, res_local, boxsize_local, buf_cells = run_variant(ghost_factor=1)
    print("=== decoupled: ghost_factor=2 (matches lightcone4_run_chunk.py's own mechanism) ===")
    pos_b, _, _, _ = run_variant(ghost_factor=2)

    slab_a = render_slice(pos_a, res_local, boxsize_local, buf_cells)
    slab_b = render_slice(pos_b, res_local, boxsize_local, buf_cells)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/ghost_ab_test.npz",
             slab_a=slab_a, slab_b=slab_b)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_a.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("CONTROL: ghost_factor=1 (no decoupling)")
    axes[1].imshow(slab_b.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("DECOUPLED: ghost_factor=2")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/ghost_ab_test.png", dpi=140)
    print("saved comparison")
    print("DONE")
