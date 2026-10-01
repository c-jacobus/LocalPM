"""Fix validation: periodic wraparound in the buffer extraction has been isolated as the root
cause of the ringing (diagnose_wraparound_ringing.py / diagnose_wraparound_nodecoupling.py --
reproduced with plain eager code, no decoupling, no JIT/scan; IC-level extraction is clean, so the
defect is dynamical, a spurious standing wave excited by the open-boundary field solver reacting
to a buffer that periodically wraps back onto "the other side of the universe"). This tests the
fix: build the super-box with enough margin around the tiled footprint (OFFSET below) that NEITHER
chunk's buffer ever needs modular wraparound, holding chunk position (ix=1 of 2, the same
triple-adjacent-wrap geometry as chunk3), a_end, N_P, buffer width, and resolution all identical to
the ringing case in diagnose_wraparound_nodecoupling.py.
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
from lightcone_run_chunk_buffered import extract_cube_general_numpy, _compute_ghost_phi
from lightcone4_extract import _block_average

RES_SUPER = 600   # padding so the 2-chunk (512) + buffer (38 each side) footprint, offset, never
                  # wraps on any axis -- INCLUDING the ghost face lookups (lo-1)%RES_SUPER /
                  # hi%RES_SUPER, which still wrap even when the local PARTICLE extraction doesn't,
                  # if the chunk edge sits exactly at global index 0 or RES_SUPER (caught: OFFSET=38
                  # was exactly buf_cells, putting lo_y=0 exactly, so idx_y_lo=(0-1)%588=587 still
                  # wrapped even though extraction itself didn't). Needs OFFSET>buf_cells AND
                  # RES_SUPER>OFFSET+550 strictly. (640 OOM'd DISCO-DJ's own 2LPT FFT workspace --
                  # keep this as small as the no-wrap constraint allows.)
DX = 3.90625      # held identical to diagnose_wraparound_nodecoupling.py's own local dx
BOXSIZE_SUPER = RES_SUPER * DX
RES_SUB_CORE = 256
BUFFER_MPC = 150.0
CS = 1.0
# TAU held IDENTICAL to diagnose_wraparound_nodecoupling.py's own value (computed from ITS
# BOXSIZE_SUPER=2000, not this file's own larger padded box) -- padding to avoid wraparound changes
# BOXSIZE_SUPER, which would otherwise silently change K_F_SUPER and hence TAU too, confounding the
# wraparound-alone A/B comparison with an uncontrolled damping difference.
K_F_SUPER_REF = 2 * onp.pi / 2000.0
TAU = hyperbolic.critical_damping(CS, K_F_SUPER_REF)
A_INI = 1.0 / (1.0 + 49.0)
N_P = 16
A_END = 0.732162  # chunk1's own real a_end -- already confirmed clean at res_ghost=RES_SUPER (no
                  # decoupling); this file tests res_ghost=300 (factor=2 decoupling) at the SAME
                  # RES_SUB_CORE=256 as production, isolating decoupling-at-this-resolution alone.
OFFSET = 40       # > buf_cells=38 strictly, so lo_y-1=1>=0; RES_SUPER=600 > OFFSET+550=590 strictly,
                  # so hi_x=590<600 -- BOTH the extraction AND the ghost face lookups stay unwrapped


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


def run_wrapping_chunk(cosmo, q_grid, gp_grid, gm_grid, ix, iy, iz, res_ghost=RES_SUPER):
    buf_cells = int(round(BUFFER_MPC / DX))
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    print(f"    ... lo/hi_x=({lo_x},{hi_x}) lo/hi_y=({lo_y},{hi_y}) lo/hi_z=({lo_z},{hi_z}) "
          f"extraction wraps: x={hi_x > RES_SUPER or lo_x < 0}, y={hi_y > RES_SUPER or lo_y < 0}, "
          f"z={hi_z > RES_SUPER or lo_z < 0}")
    print(f"    ... ghost-face wraps: x_lo={(lo_x - 1) < 0}, x_hi={hi_x >= RES_SUPER}, "
          f"y_lo={(lo_y - 1) < 0}, y_hi={hi_y >= RES_SUPER}, "
          f"z_lo={(lo_z - 1) < 0}, z_hi={hi_z >= RES_SUPER}")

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
    q_full = jnp.asarray(q_ghost.reshape(-1, 3), dtype=jnp.float64)
    gp_full = jnp.asarray(gp_ghost.reshape(-1, 3), dtype=jnp.float64)
    gm_full = jnp.asarray(gm_ghost.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full.shape[0]
    chunk_size_full = max(1, (res_ghost ** 3) // 64)
    print(f"    ... res_ghost={res_ghost} (factor={factor})")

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

        phi_2lpt_full = _compute_ghost_phi(q_full, gp_full, gm_full, D_mid, E_mid,
                                           n_part_full, res_ghost, BOXSIZE_SUPER, chunk_size_full)
        # Build wraparound-safe ghost face slices via explicit modular index arrays, mapped onto
        # the (possibly decoupled) ghost mesh via exact floor-division -- matches lightcone4_run_
        # chunk.py's own (fixed) convention.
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

    print("=== chunk1-like (ix=1 of 2, RES_SUB_CORE=256), res_ghost=600 (NO decoupling) ===")
    pos_nd, res_local, boxsize_local, buf_cells = run_wrapping_chunk(
        cosmo, q_grid, gp_grid, gm_grid, ix=1, iy=0, iz=0, res_ghost=RES_SUPER)
    slab_nd = render_slice(pos_nd, res_local, boxsize_local, buf_cells, 440.0, 480.0)

    print("=== chunk1-like (ix=1 of 2, RES_SUB_CORE=256), res_ghost=300 (factor=2 decoupling) ===")
    pos_d2, _, _, _ = run_wrapping_chunk(
        cosmo, q_grid, gp_grid, gm_grid, ix=1, iy=0, iz=0, res_ghost=300)
    slab_d2 = render_slice(pos_d2, res_local, boxsize_local, buf_cells, 440.0, 480.0)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/decoupling_256_2chunk.npz",
             slab_nd=slab_nd, slab_d2=slab_d2)

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    axes[0].imshow(slab_nd.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[0].set_title("RES_SUB_CORE=256, NO decoupling")
    axes[1].imshow(slab_d2.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
    axes[1].set_title("RES_SUB_CORE=256, factor=2 decoupling")
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/decoupling_256_2chunk.png", dpi=140)
    print("saved")
    print("DONE")
