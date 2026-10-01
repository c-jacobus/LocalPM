"""Last remaining untested variable: does the FINER dx itself (3.90625 Mpc/h, matching the actual
ringing case's local resolution) trigger ringing in the SIMPLE, established, non-JIT, non-chunked
open-boundary code (buffer_width_test.py's own style), when the super-box is sized so NO ghost
decoupling is needed at all (ghost dx == local dx exactly)?

Every other candidate has been directly tested and ruled out: ghost mesh resolution/decoupling
degree, onion-shell selection timing, tile-boundary periodicity in assembly, buffer width, genuine
wave propagation at short duration/N_P in a plain periodic box, the open-boundary mechanism itself
at COARSE resolution (dx=7.8125), and the particle-inflow BC. This isolates RESOLUTION (dx) alone,
holding the implementation style at its simplest (no jax.jit, no chunk_size, no jax.lax.scan --
byte-for-byte buffer_width_test.py's own established loop), so a positive result here would also
rule out the lightcone code's own JIT/chunking machinery as a confound.

BOXSIZE_SUPER=2000, RES_SUPER=512 -> DX=3.90625 (matches the real ringing case's local dx exactly).
RES_SUB_CORE=256 (matches the real ringing case). Buffer=150 Mpc/h (buf_cells=38, matches).
"""
import json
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

BOXSIZE_SUPER = 2000.0
RES_SUPER = 512   # DX = 2000/512 = 3.90625, matching the real ringing case's local dx exactly
DX = BOXSIZE_SUPER / RES_SUPER
RES_SUB_CORE = 256
LO_CORE = (RES_SUPER - RES_SUB_CORE) // 2
HI_CORE = LO_CORE + RES_SUB_CORE
BUFFER_MPC = 150.0
CS = 1.0
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)


def build_super_box():
    t0 = time.time()
    dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
    dj = (dj.with_timetables()
            .with_linear_ps(transfer_function="Eisenstein-Hu")
            .with_ics(white_noise_space="real", seed=bwt.SEED, convert_to_numpy=True)
            .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=True))
    cosmo = dj.cosmo
    q_grid = jnp.asarray(dj.q)
    grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
    if q_grid.ndim == 2:
        q_grid = q_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_phi_ini_grid = grad_phi_ini_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
        grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    print(f"    ... built super-box res={RES_SUPER} in {time.time()-t0:.1f}s")
    return cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid


def extract_cube(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi):
    q_local = q_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    q_local = q_local - jnp.asarray([lo * DX, lo * DX, lo * DX])
    grad_phi_ini_local = grad_phi_ini_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    grad_inv_mu2_local = grad_inv_mu2_grid[lo:hi, lo:hi, lo:hi, :].reshape(-1, 3)
    return q_local, grad_phi_ini_local, grad_inv_mu2_local


def run_open_buffered_subbox(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi, a_end, n_p):
    """Byte-for-byte buffer_width_test.run_open_buffered_subbox's own algorithm -- plain Python
    for-loop, no jax.jit, no chunk_size -- just at this file's own (finer) DX/RES_SUPER."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo, hi)
    res_local = hi - lo
    boxsize_local = res_local * DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]
    chunk_size_full = max(1, n_part_full // 64)

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((RES_SUPER,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RES_SUPER, BOXSIZE_SUPER,
                                  dtype_num=64, worder=2, chunk_size=chunk_size_full)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[(lo - 1) % RES_SUPER, lo:hi, lo:hi],
            "x_hi": phi_2lpt_full[hi % RES_SUPER, lo:hi, lo:hi],
            "y_lo": phi_2lpt_full[lo:hi, (lo - 1) % RES_SUPER, lo:hi],
            "y_hi": phi_2lpt_full[lo:hi, hi % RES_SUPER, lo:hi],
            "z_lo": phi_2lpt_full[lo:hi, lo:hi, (lo - 1) % RES_SUPER],
            "z_hi": phi_2lpt_full[lo:hi, lo:hi, hi % RES_SUPER],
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

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


def render_slice(pos, n_part, boxsize_local, res_local, buf_cells, z_lo=0.0, z_hi=40.0):
    dx = boxsize_local / res_local
    mesh0 = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
    delta = onp.asarray(scatter(mesh0, pos, n_part, res_local, boxsize_local, dtype_num=64, worder=4))
    buf_mpc = buf_cells * dx
    iz0 = int(round((buf_mpc + z_lo) / dx)); iz1 = max(iz0 + 1, int(onp.ceil((buf_mpc + z_hi) / dx)))
    return delta[:, :, iz0:iz1].mean(axis=2)


if __name__ == "__main__":
    t0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = build_super_box()
    print(f"setup: {time.time()-t0:.1f}s")

    buf_cells = int(round(BUFFER_MPC / DX))
    lo_cb = LO_CORE - buf_cells
    hi_cb = HI_CORE + buf_cells
    print(f"DX={DX:.5f}, buf_cells={buf_cells}, core+buffer=[{lo_cb},{hi_cb})")

    configs = [("a_end=1.0, n_p=6 (validated)", 1.0, 6),
              ("a_end=0.42, n_p=16 (short+lightcone-like)", 0.42, 16)]

    slabs = {}
    for label, a_end, n_p in configs:
        print(f"=== {label} ===")
        t1 = time.time()
        pos, n_part, boxsize_local, res_local = run_open_buffered_subbox(
            cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_cb, hi_cb, a_end, n_p)
        print(f"    ... {time.time()-t1:.1f}s")
        slabs[label] = render_slice(pos, n_part, boxsize_local, res_local, buf_cells)

    onp.savez("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/finedx_matrix.npz",
             **{f"s{i}": v for i, v in enumerate(slabs.values())})

    cmap_grey = copy.copy(plt.get_cmap("gray_r")); cmap_grey.set_under("white")
    fig, axes = plt.subplots(1, 2, figsize=(14, 7))
    for ax, (label, slab) in zip(axes, slabs.items()):
        ax.imshow(slab.T + 1.0, origin="lower", norm=LogNorm(vmin=0.1, vmax=10), cmap=cmap_grey)
        ax.set_title(label)
    fig.tight_layout()
    fig.savefig("/tmp/claude-95809/-global-u1-c-cjacobus-LocalPM/404a35b2-35a5-4693-b9ea-0d441949892a/scratchpad/finedx_matrix.png", dpi=140)
    print("saved")
    print("DONE")
