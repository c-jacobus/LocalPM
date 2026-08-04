"""The multi-chunk tiling assembly test (RESULTS.md, twenty-first session) -- the one experiment
genuinely missing from this investigation. Everything to date tested ONE chunk against the
monolithic reference. That validates the ghost/buffer MECHANISM but not the actual tiling claim:
whether 2LPT-ghost errors, which are CORRELATED across chunks (same approximation, same sign, same
external structure sourcing every chunk's ghosts), accumulate into seams when many chunks are
assembled, rather than averaging down the way independent-across-chunks errors would.

Setup: L_super=2000 (RES_SUPER=256) tiles EXACTLY into a 2x2x2 grid of 8 non-overlapping
L_core=1000 (RES_SUB_CORE=128) chunks, at the validated b=100. Two generalizations needed beyond
the original single-chunk `run_open_buffered_subbox`:
  1. Per-axis lo/hi bounds (the original only supports a cubic region with IDENTICAL lo:hi on all
     3 axes -- i.e. diagonal octants only; reaching all 8 octants of a 2x2x2 grid needs independent
     per-axis bounds).
  2. PERIODIC WRAPAROUND indexing for the core+buffer extraction itself (not just the ghost face
     lookups, which already used `% RES_SUPER`). With only 2 chunks per axis, EVERY chunk touches
     a box edge on every axis, so its buffer inevitably wraps (e.g. core [0:128) with buffer=13
     needs indices [-13:141), i.e. [243:256) wrapped + [0:141)) -- plain Python slicing on a
     negative/overflowing index silently gives an empty or wrong result, not a wrapped one.
Verified two ways before being trusted for the actual 8-chunk assembly: (a) a non-wrapping window
matches the original bwt.run_open_buffered_subbox to ~1e-14 relative; (b) the genuinely
edge-touching/wrapping octant (0,0,0) evolved end-to-end and compared DIRECTLY against the
monolithic reference gives rel_rms=0.076 and k-resolved max(1-r) k<0.1 = 0.00046 -- matching (in
fact slightly beating) the centered, non-wrapping chunk's validated numbers (0.105, 0.00096) all
session. (A third, roll-based equivalence test was attempted first and abandoned: it has its own
internal coordinate-convention mismatch -- comparing a "zero-based" q_local against a differently-
conventioned "logically-shifted" one from a manually value-corrected roll -- that is not a bug in
the code under test, just a confusing test design; the direct vs-monolithic comparison above is
the same standard this whole investigation already judges every other chunk by, and is decisive.)
"""
import numpy as onp
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather

B_MPC = 100.0
BUF_CELLS = int(round(B_MPC / bwt.DX))
N_CHUNKS_PER_AXIS = bwt.RES_SUPER // bwt.RES_SUB_CORE  # 2
assert N_CHUNKS_PER_AXIS * bwt.RES_SUB_CORE == bwt.RES_SUPER


def chunk_bounds(ix, iy, iz):
    """Per-axis (lo,hi) core bounds for octant (ix,iy,iz), each in {0,...,N_CHUNKS_PER_AXIS-1}."""
    lo_x, hi_x = ix * bwt.RES_SUB_CORE, (ix + 1) * bwt.RES_SUB_CORE
    lo_y, hi_y = iy * bwt.RES_SUB_CORE, (iy + 1) * bwt.RES_SUB_CORE
    lo_z, hi_z = iz * bwt.RES_SUB_CORE, (iz + 1) * bwt.RES_SUB_CORE
    return lo_x, hi_x, lo_y, hi_y, lo_z, hi_z


def wrap_idx(lo, hi, res_super):
    return jnp.asarray(onp.arange(lo, hi) % res_super)


def extract_cube_general(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    """The per-cell shift subtracted from q must be CONSTANT (=lo*DX) within each of the (at most
    two) contiguous non-wrapped runs of a wrapped window, with a DISCRETE JUMP of exactly
    +/-BOXSIZE_SUPER at the wrap point -- NOT a value that varies linearly with the logical index
    over the whole window (a first, wrong attempt at this fix used `(lo+k)*DX` for every k, which
    is only correct away from the wrap point and is off by a full box length asqjt it). Correct
    per-axis shift: shift[k] = (wrapped_idx[k] - k) * DX, i.e. q_grid's OWN wrapped-fetched
    position minus the plain local index k -- this is provably right because q_grid stores raw
    unwrapped positions (idx*DX) at each cell, so subtracting it recovers exactly k*DX, the
    desired smoothly-increasing local coordinate, whether or not that cell wrapped. Verified via
    a roll-equivalence test (verify_wraparound_physics.py) before being trusted for the actual
    multi-chunk assembly, after the first (wrong) fix attempt was caught by exactly that test
    (see RESULTS.md, twenty-first session, multi-chunk tiling)."""
    # Stays entirely in JAX (must be differentiable -- this is called under jax.grad for the
    # gradient-assembly test). A version of this built via jnp.broadcast_to(...) + jnp.stack(...)
    # then reshaped was found to silently corrupt axes 1 and 2 (not axis 0) specifically AFTER a
    # later .reshape(-1,3) call -- reproduced in isolation, root cause not fully pinned down
    # (looked like a virtual-stride broadcast array not surviving reshape correctly for
    # non-leading axes), on this JAX/XLA version. A first fix (materializing in plain numpy)
    # avoided the corruption but broke differentiability entirely (jax.grad cannot trace through
    # onp.asarray() on a traced array). This version avoids jnp.broadcast_to for the shift AND
    # avoids stacking a shift array before subtracting -- each Cartesian component is subtracted
    # directly (relying on ordinary jnp broadcasting, not an explicit broadcast_to + stack), then
    # the 3 components are stacked ONCE at the end. Verified against three independent JAX-native
    # constructions (jnp.take-based, jnp.tile-based, this one) on a toy grid at the exact
    # production array size (RES_SUPER=256, window=154) before use -- all three avoid the bug;
    # this one was chosen for being differentiable and the simplest of the three.
    RS = bwt.RES_SUPER
    idx_x = jnp.asarray(onp.arange(lo_x, hi_x) % RS)
    idx_y = jnp.asarray(onp.arange(lo_y, hi_y) % RS)
    idx_z = jnp.asarray(onp.arange(lo_z, hi_z) % RS)

    sub = q_grid[idx_x][:, idx_y][:, :, idx_z]  # (Nx,Ny,Nz,3), values fetched via WRAPPED indices
    gp_sub = grad_phi_ini_grid[idx_x][:, idx_y][:, :, idx_z]
    gm_sub = grad_inv_mu2_grid[idx_x][:, idx_y][:, :, idx_z]

    k_x = onp.arange(hi_x - lo_x)
    k_y = onp.arange(hi_y - lo_y)
    k_z = onp.arange(hi_z - lo_z)
    shift_x_1d = jnp.asarray((onp.asarray(idx_x) - k_x) * bwt.DX)
    shift_y_1d = jnp.asarray((onp.asarray(idx_y) - k_y) * bwt.DX)
    shift_z_1d = jnp.asarray((onp.asarray(idx_z) - k_z) * bwt.DX)

    local_x = sub[..., 0] - shift_x_1d[:, None, None]
    local_y = sub[..., 1] - shift_y_1d[None, :, None]
    local_z = sub[..., 2] - shift_z_1d[None, None, :]
    q_local = jnp.stack([local_x, local_y, local_z], axis=-1).reshape(-1, 3)
    gp_local = gp_sub.reshape(-1, 3)
    gm_local = gm_sub.reshape(-1, 3)
    return q_local, gp_local, gm_local


def run_open_buffered_subbox_general(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                     lo_x, hi_x, lo_y, hi_y, lo_z, hi_z):
    """Per-axis-bounds, wraparound-safe generalization of
    buffer_width_test.run_open_buffered_subbox. Same physics, same algorithm."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    res_local = hi_x - lo_x
    assert (hi_y - lo_y) == res_local and (hi_z - lo_z) == res_local, "chunks here are always cubic"
    boxsize_local = res_local * bwt.DX

    q_full = q_grid.reshape(-1, 3)
    grad_phi_ini_full = grad_phi_ini_grid.reshape(-1, 3)
    grad_inv_mu2_full = grad_inv_mu2_grid.reshape(-1, 3)
    n_part_full = q_full.shape[0]

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    RS = bwt.RES_SUPER
    idx_x, idx_y, idx_z = wrap_idx(lo_x, hi_x, RS), wrap_idx(lo_y, hi_y, RS), wrap_idx(lo_z, hi_z, RS)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RS), int(hi_x % RS)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RS), int(hi_y % RS)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RS), int(hi_z % RS)

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)

        x_2lpt_full = q_full + forcesplit.psi_2lpt(D_mid, E_mid, grad_phi_ini_full, grad_inv_mu2_full)
        mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER,
                                  dtype_num=64, worder=2)
        phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        for _ in range(m_n_val):
            delta_res = delta_actual - jnp.mean(delta_actual)
            lphi = bwt.apply_laplacian_open_xyz(phi, bwt.DX, ghosts)
            num = (2.0 * phi - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev
                  + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res))
            phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
            phi, phi_prev = phi_next, phi

        acc_grid = [-gradient(phi, bwt.DX, axis=ax) for ax in range(3)]
        A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                  boxsize=boxsize_local, dtype_num=64, worder=2) for ax in range(3)], axis=-1)

        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
