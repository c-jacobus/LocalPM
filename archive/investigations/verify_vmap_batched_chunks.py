"""Proof-of-concept + correctness check for batching multiple chunks' dynamics via `jax.vmap`
instead of a serial Python loop (this session, chasing the user's <30s-TOTAL-for-the-whole-box
target). Currently `multi_chunk_resolution_scan.py`'s 8-chunk loop calls
`run_open_buffered_subbox_prextracted_checkpointed` once per chunk, SERIALLY -- each call is its
own independent `jax.lax.scan`-based computation at a resolution (res_local~358-410) that likely
does not saturate a single A100's compute/memory throughput on its own. Batching all N chunks into
ONE vmapped computation processes N x the data per kernel launch, potentially approaching the
WALL TIME of a SINGLE chunk for ALL N chunks combined if the GPU was under-utilized before.

Small-scale (res_super=48, N_P=4, 2 chunks) proof of concept: builds a batched version of
`_run_open_buffered_subbox_core`'s own per-step logic (ghost history computed ONCE, shared;
per-chunk q_local/kernels/index arrays stacked into a batch dimension; the whole step vmapped),
and compares against running the SAME 2 chunks through the existing, validated
`run_open_buffered_subbox_general_checkpointed` SERIALLY. Must match to near machine precision
before this technique is trusted at production scale.
"""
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

bwt.RES_SUPER = 48
bwt.BOXSIZE_SUPER = 300.0
bwt.RES_SUB_CORE = 24
bwt.DX = bwt.BOXSIZE_SUPER / bwt.RES_SUPER
bwt.A_INI = 1.0 / 11
bwt.A_END = 1.0
bwt.N_P = 4
bwt.CS = 1.0
K_F = 2 * onp.pi / bwt.BOXSIZE_SUPER
bwt.TAU = 2 * bwt.CS * K_F

dj = DiscoDJ(dim=3, res=bwt.RES_SUPER, boxsize=bwt.BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q_grid = jnp.asarray(dj.q)
grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
if q_grid.ndim == 2:
    q_grid = q_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    grad_phi_ini_grid = grad_phi_ini_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

RS = bwt.RES_SUPER
BUF = 4
RES_SUB_CORE = 24  # 2 chunks of 24 tile the 48-cell box exactly along every axis
CHUNK_BOUNDS = [(0, 0, 0), (0, 0, RES_SUB_CORE)]  # two cubic octants, differing only along z
N_CHUNKS = 2
res_local = RES_SUB_CORE + 2 * BUF

# --- Reference: run each chunk serially through the EXISTING, validated entry point ---
pos_refs = []
for (lo_x, lo_y, lo_z) in CHUNK_BOUNDS:
    hi_x, hi_y, hi_z = lo_x + RES_SUB_CORE, lo_y + RES_SUB_CORE, lo_z + RES_SUB_CORE
    pos_ref, n_part_ref, boxsize_ref, res_ref = run_open_buffered_subbox_general_checkpointed(
        cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
        lo_x - BUF, hi_x + BUF, lo_y - BUF, hi_y + BUF, lo_z - BUF, hi_z + BUF, use_checkpoint=True)
    pos_refs.append(onp.asarray(pos_ref))
    print(f"serial chunk ({lo_x},{lo_y},{lo_z}): pos norm={onp.linalg.norm(pos_ref):.6f} n_part={n_part_ref} res={res_ref}")

# --- Batched: build per-chunk local kernels + index arrays, vmap the shared dynamics ---
q_locals, gp_locals, gm_locals = [], [], []
idx_xs, idx_ys, idx_zs = [], [], []
idx_x_los, idx_x_his, idx_y_los, idx_y_his, idx_z_los, idx_z_his = [], [], [], [], [], []
for (lo_x, lo_y, lo_z) in CHUNK_BOUNDS:
    hi_x, hi_y, hi_z = lo_x + RES_SUB_CORE, lo_y + RES_SUB_CORE, lo_z + RES_SUB_CORE
    lo_x_b, hi_x_b = lo_x - BUF, hi_x + BUF
    lo_y_b, hi_y_b = lo_y - BUF, hi_y + BUF
    lo_z_b, hi_z_b = lo_z - BUF, hi_z + BUF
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


x_b, pi_b, phi_b, phi_prev_b = jax.vmap(single_chunk_init)(q_local_batch, gp_local_batch, gm_local_batch)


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

pos_batched = onp.asarray(x_b.reshape(N_CHUNKS, -1, 3))

all_ok = True
for i in range(N_CHUNKS):
    rel = onp.linalg.norm(pos_batched[i] - pos_refs[i]) / onp.linalg.norm(pos_refs[i])
    ok = rel < 1e-10
    all_ok &= ok
    print(f"chunk {i}: rel_diff (batched vs serial reference) = {rel:.3e}  {'OK' if ok else 'MISMATCH'}")

print("PASS -- vmap-batched dynamics match serial reference to near machine precision" if all_ok else
     "FAIL -- DO NOT TRUST vmap batching for this pipeline")
