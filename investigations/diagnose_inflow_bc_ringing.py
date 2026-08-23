"""Decisive follow-up: the open-boundary mechanism alone (buffer_width_test.py's own established
code, no lightcone parts) does NOT ring at any duration/N_P tested. Every lightcone test that DID
ring included the particle-inflow BC (shell_width=1 -- resets the outermost 1-cell shell's
position+momentum to the 2LPT prediction EVERY step, buffer_inflow_bc.py's own established fix for
the "missing particle" buffer-edge deficit). This is the one remaining ingredient never tested in
isolation at the actual ringing resolution (256^3/chunk). Reruns chunk 3 (the most dramatic ringing
case) at the identical production config, with shell_width=0 (inflow BC OFF) vs shell_width=1
(current production, ON), holding everything else fixed.
"""
import diagnose_ghost_ringing_hires as t
import numpy as onp
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
import copy
import time

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient
from buffer_width_test import apply_laplacian_open_xyz
from lightcone_run_chunk_buffered import cheap_cosmo, extract_cube_general_numpy, _compute_ghost_phi
from lightcone_geometry import build_lightcone_geometry


def run_variant_shell(res_ghost, shell_width, ix=3, iy=0, iz=0):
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

    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, t.RES_SUPER, t.DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]
    del q_grid, gp_grid, gm_grid

    with onp.load(t.GHOST512_PATH) as d:
        q_ghost_grid = d["q_grid_ghost"]; gp_ghost_grid = d["grad_phi_ini_grid_ghost"]
        gm_ghost_grid = d["grad_inv_mu2_grid_ghost"]
    q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full_ghost = q_full_flat.shape[0]
    chunk_size_full = max(1, (res_ghost ** 3) // 64)
    del q_ghost_grid, gp_ghost_grid, gm_ghost_grid

    idx_x = t.fine_to_ghost(onp.arange(lo_x, hi_x)) if hasattr(t, "fine_to_ghost") else None
    def fine_to_ghost(fine_idx_arr):
        factor = t.RES_SUPER // res_ghost
        return jnp.asarray((onp.asarray(fine_idx_arr) // factor) % res_ghost)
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
    print(f"    ... a_end={a_end:.6f}, shell_width={shell_width}")

    schedule = driver.bullfrog_schedule(cosmo, t.A_INI, a_end, t.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, t.A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
    phi_prev = phi

    if shell_width > 0:
        shell_lo = shell_width * t.DX
        shell_hi = (res_local - shell_width) * t.DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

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

        phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          n_part_full_ghost, res_ghost, t.BOXSIZE_SUPER, chunk_size_full)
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
            lphi = apply_laplacian_open_xyz(phi_c, t.DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * t.TAU * deta_n_val) * phi_prev_c
                  + t.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * t.TAU * deta_n_val)
            return (phi_next, phi_c), None
        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        acc_grid = [-gradient(phi, t.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2)
                          for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda") / cosmo.Dplusda(a_new))
            x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, gp_local, gm_local)
            pi_2lpt_local_new = gp_local + dEdD_new * gm_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
        x, pi = x1, pi1

    print(f"    ... shell_width={shell_width}: dynamics {time.time()-t1:.1f}s, total {time.time()-t0:.1f}s")
    return onp.asarray(x), res_local, boxsize_local, buf_cells


if __name__ == "__main__":
    print("=== chunk3, shell_width=0 (inflow BC OFF) ===")
    pos_off, res_local, boxsize_local, buf_cells = run_variant_shell(res_ghost=512, shell_width=0)
    print("=== chunk3, shell_width=1 (inflow BC ON, current production) ===")
    pos_on, _, _, _ = run_variant_shell(res_ghost=512, shell_width=1)

    slab_off = t.render_slice(pos_off, res_local, boxsize_local, buf_cells, 0.0, 40.0)
    slab_on = t.render_slice(pos_on, res_local, boxsize_local, buf_cells, 0.0, 40.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/inflow_bc_test.npz",
             slab_off=slab_off, slab_on=slab_on)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_off.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("chunk3, shell_width=0 (inflow BC OFF)")
    axes[1].imshow(slab_on.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("chunk3, shell_width=1 (inflow BC ON)")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/inflow_bc_test.png", dpi=140)
    print("saved")
    print("DONE")
