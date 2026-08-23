"""Speed comparison: serial (one chunk at a time) vs vmap-batched (all chunks at once) dynamics,
at a scale big enough to be informative but still cheap to iterate on (res_super=128, 8 chunks --
matches the production octant/buffer geometry, just at lower resolution). Builds on the verified-
correct pattern from `verify_vmap_batched_chunks.py`.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
from discodj import DiscoDJ
from hyppm import driver, forcesplit
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather
from multi_chunk_tiling import extract_cube_general, wrap_idx
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed

RES_SUPER = 128
BOXSIZE_SUPER = 1000.0
RES_SUB_CORE = 64
BUF_CELLS = 13  # ~100 Mpc/h at this dx (7.8125)
N_P = 6

bwt.RES_SUPER = RES_SUPER
bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
bwt.RES_SUB_CORE = RES_SUB_CORE
bwt.DX = BOXSIZE_SUPER / RES_SUPER
bwt.A_INI = 1.0 / 50
bwt.A_END = 1.0
bwt.N_P = N_P
bwt.CS = 1.0
K_F = 2 * onp.pi / BOXSIZE_SUPER
bwt.TAU = 2 * bwt.CS * K_F

dj = DiscoDJ(dim=3, res=RES_SUPER, boxsize=BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q_grid = jnp.asarray(dj.q)
grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
if q_grid.ndim == 2:
    q_grid = q_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    grad_phi_ini_grid = grad_phi_ini_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)
    grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(RES_SUPER, RES_SUPER, RES_SUPER, 3)

RS = RES_SUPER
CHUNK_ORIGINS = [(ix * RES_SUB_CORE, iy * RES_SUB_CORE, iz * RES_SUB_CORE)
                 for ix in range(2) for iy in range(2) for iz in range(2)]
N_CHUNKS = len(CHUNK_ORIGINS)
res_local = RES_SUB_CORE + 2 * BUF_CELLS

print(f"=== res_super={RES_SUPER} res_sub_core={RES_SUB_CORE} buf_cells={BUF_CELLS} "
     f"res_local={res_local} n_chunks={N_CHUNKS} ===")

# --- SERIAL timing ---
t0 = time.time()
for (lo_x, lo_y, lo_z) in CHUNK_ORIGINS:
    hi_x, hi_y, hi_z = lo_x + RES_SUB_CORE, lo_y + RES_SUB_CORE, lo_z + RES_SUB_CORE
    pos_ref, n_part_ref, boxsize_ref, res_ref = run_open_buffered_subbox_general_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
        lo_x - BUF_CELLS, hi_x + BUF_CELLS, lo_y - BUF_CELLS, hi_y + BUF_CELLS,
        lo_z - BUF_CELLS, hi_z + BUF_CELLS, use_checkpoint=True)
    jax.block_until_ready(pos_ref)
t_serial = time.time() - t0
print(f"SERIAL: {t_serial:.2f}s for {N_CHUNKS} chunks ({t_serial/N_CHUNKS:.2f}s/chunk)")

# --- BATCHED setup ---
q_locals, gp_locals, gm_locals = [], [], []
idx_xs, idx_ys, idx_zs = [], [], []
idx_x_los, idx_x_his, idx_y_los, idx_y_his, idx_z_los, idx_z_his = [], [], [], [], [], []
for (lo_x, lo_y, lo_z) in CHUNK_ORIGINS:
    hi_x, hi_y, hi_z = lo_x + RES_SUB_CORE, lo_y + RES_SUB_CORE, lo_z + RES_SUB_CORE
    lo_x_b, hi_x_b = lo_x - BUF_CELLS, hi_x + BUF_CELLS
    lo_y_b, hi_y_b = lo_y - BUF_CELLS, hi_y + BUF_CELLS
    lo_z_b, hi_z_b = lo_z - BUF_CELLS, hi_z + BUF_CELLS
    q_l, gp_l, gm_l = extract_cube_general(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                           lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b)
    q_locals.append(q_l); gp_locals.append(gp_l); gm_locals.append(gm_l)
    idx_xs.append(wrap_idx(lo_x_b, hi_x_b, RS)); idx_ys.append(wrap_idx(lo_y_b, hi_y_b, RS)); idx_zs.append(wrap_idx(lo_z_b, hi_z_b, RS))
    idx_x_los.append((lo_x_b - 1) % RS); idx_x_his.append(hi_x_b % RS)
    idx_y_los.append((lo_y_b - 1) % RS); idx_y_his.append(hi_y_b % RS)
    idx_z_los.append((lo_z_b - 1) % RS); idx_z_his.append(hi_z_b % RS)

q_local_batch = jnp.stack(q_locals); gp_local_batch = jnp.stack(gp_locals); gm_local_batch = jnp.stack(gm_locals)
idx_x_batch = jnp.stack(idx_xs); idx_y_batch = jnp.stack(idx_ys); idx_z_batch = jnp.stack(idx_zs)
idx_x_lo_batch = jnp.asarray(idx_x_los); idx_x_hi_batch = jnp.asarray(idx_x_his)
idx_y_lo_batch = jnp.asarray(idx_y_los); idx_y_hi_batch = jnp.asarray(idx_y_his)
idx_z_lo_batch = jnp.asarray(idx_z_los); idx_z_hi_batch = jnp.asarray(idx_z_his)

q_full_flat = q_grid.reshape(-1, 3)
gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
n_part_full = q_full_flat.shape[0]

dtype = jnp.float64
n_part_local = q_local_batch.shape[1]
boxsize_local = res_local * bwt.DX
shape_local = (res_local,) * 3

schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)


def single_chunk_init(q_local, gp_local, gm_local):
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)
    mesh0 = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    return x, pi, phi, phi


def single_chunk_step(x, pi, phi, phi_prev, idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi,
                      idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi, phi_full_for_ghosts,
                      alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val):
    x_mid = x + ddrift1_n * pi
    mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
    delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                           dtype_num=64, worder=2)
    ghosts = {
        "x_lo": phi_full_for_ghosts[idx_x_lo][idx_y][:, idx_z],
        "x_hi": phi_full_for_ghosts[idx_x_hi][idx_y][:, idx_z],
        "y_lo": phi_full_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
        "y_hi": phi_full_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
        "z_lo": phi_full_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
        "z_hi": phi_full_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
    }
    delta_res_frozen = delta_actual - jnp.mean(delta_actual)

    def substep_body(carry, _):
        phi_c, phi_prev_c = carry
        lphi = bwt.apply_laplacian_open_xyz(phi_c, bwt.DX, ghosts)
        num = (2.0 * phi_c - (1.0 - 0.5 * bwt.TAU * deta_n_val) * phi_prev_c
              + bwt.CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
        phi_next = num / (1.0 + 0.5 * bwt.TAU * deta_n_val)
        return (phi_next, phi_c), None
    (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

    acc_grid = [-gradient(phi_c, bwt.DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                              boxsize=boxsize_local, dtype_num=64, worder=2)
                      for ax in range(3)], axis=-1)
    pi1 = alpha_n * pi + beta_n * A_mid
    x1 = x_mid + ddrift2_n * pi1
    return x1, pi1, phi_c, phi_prev_c


t0 = time.time()
x_b, pi_b, phi_b, phi_prev_b = jax.vmap(single_chunk_init)(q_local_batch, gp_local_batch, gm_local_batch)
jax.block_until_ready(x_b)

for n in range(bwt.N_P):
    alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
    ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
    D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
    E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
    deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)

    x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
    mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)

    step_fn = jax.vmap(
        lambda x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh:
            single_chunk_step(x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh,
                              phi_2lpt_full, alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val))
    x_b, pi_b, phi_b, phi_prev_b = step_fn(x_b, pi_b, phi_b, phi_prev_b,
                                          idx_x_batch, idx_y_batch, idx_z_batch,
                                          idx_x_lo_batch, idx_x_hi_batch,
                                          idx_y_lo_batch, idx_y_hi_batch,
                                          idx_z_lo_batch, idx_z_hi_batch)
jax.block_until_ready(x_b)
t_batched = time.time() - t0
print(f"BATCHED (vmap, includes its own JIT compile): {t_batched:.2f}s for {N_CHUNKS} chunks "
     f"({t_batched/N_CHUNKS:.2f}s/chunk-equivalent)")

# Run batched a SECOND time (same shapes -- should hit compiled cache, isolating steady-state cost)
t0 = time.time()
x_b2, pi_b2, phi_b2, phi_prev_b2 = jax.vmap(single_chunk_init)(q_local_batch, gp_local_batch, gm_local_batch)
jax.block_until_ready(x_b2)
for n in range(bwt.N_P):
    alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
    ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
    D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
    E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
    deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
    x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
    mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER, dtype_num=64, worder=2)
    phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
    step_fn = jax.vmap(
        lambda x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh:
            single_chunk_step(x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh,
                              phi_2lpt_full, alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val))
    x_b2, pi_b2, phi_b2, phi_prev_b2 = step_fn(x_b2, pi_b2, phi_b2, phi_prev_b2,
                                              idx_x_batch, idx_y_batch, idx_z_batch,
                                              idx_x_lo_batch, idx_x_hi_batch,
                                              idx_y_lo_batch, idx_y_hi_batch,
                                              idx_z_lo_batch, idx_z_hi_batch)
jax.block_until_ready(x_b2)
t_batched2 = time.time() - t0
print(f"BATCHED (2nd call, warm cache): {t_batched2:.2f}s for {N_CHUNKS} chunks "
     f"({t_batched2/N_CHUNKS:.2f}s/chunk-equivalent)")

print(f"\nSpeedup (steady-state batched vs serial): {t_serial/t_batched2:.2f}x")
