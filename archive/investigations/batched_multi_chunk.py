"""Batched (vmap) multi-chunk dynamics -- this session's main speed lever for the user's <30s-
TOTAL-for-the-whole-512^3-box target. `bench_vmap_vs_serial.py` showed an 8.29x speedup at
res_super=128 (near-perfect scaling with chunk count) from batching all 8 chunks into ONE vmapped
computation instead of 8 serial calls -- strong evidence each individual chunk's own dynamics does
not saturate a single A100 on its own. `verify_vmap_batched_chunks.py` confirmed the batched
computation is mathematically IDENTICAL to the existing serial per-chunk entry points (~1e-16
relative), at toy scale.

This module generalizes that verified pattern to the actual production shape (N chunks, each
res_local~358-410 at res_super=512), reusing the SHARED 2LPT ghost history
(`build_2lpt_ghost_history.py`, already validated this session) for the one part that must NOT be
batched (it's identical across chunks), and vmapping everything that IS per-chunk (local particle
state, local scatter/substep-scan/force-gather). No `jax.checkpoint` here -- unlike
`checkpointed_multi_chunk.py`, this is a forward-only speed path (no gradient use case), so the
memory-for-gradients tradeoff that motivated checkpointing there doesn't apply.

Genuine open question this module exists to answer empirically, not assume: does batching ALL 8
chunks simultaneously fit in 40GB at res_super=512 (persistent per-chunk state is small, ~3GB, but
transient mesh-sized arrays during the substep scan could multiply less favorably under vmap)? If
not, this same code batches ANY subset size (`chunk_group_size` chunks at a time), falling back to
partial batching rather than full serial.
"""
import jax
import jax.numpy as jnp

from hyppm import driver
from hyppm.operators import gradient
from discodj.core.scatter_and_gather import scatter, gather

import buffer_width_test as bwt
import build_2lpt_ghost_history


def extract_batch_to_cpu(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, chunk_origins, res_sub_core,
                         buf_cells, res_super):
    """Extracts each chunk's own local kernels + ghost-lookup index arrays as CPU (numpy) arrays --
    does NOT stack/upload to GPU yet. Split from `stack_batch_to_gpu` below so the caller can free
    the (grid-shaped, ~9.6GB at res_super=512) GPU-resident q_grid/grad_phi_ini_grid/grad_inv_mu2_
    grid BEFORE uploading the (also large: n_chunks x n_part_local x 3 x 8 bytes, ~26GB for 8
    chunks at res_local=358) batched local kernels -- keeping both simultaneously GPU-resident
    reproducibly OOMs a 40GB A100 (caught directly this session), the same duplication pattern
    `multi_chunk_resolution_scan.py`'s own `free_ic_during_chunks` branch exists to avoid.
    `chunk_origins`: list of (lo_x, lo_y, lo_z) CORE origins (each chunk spans
    [lo, lo+res_sub_core) before buffering)."""
    from multi_chunk_tiling import extract_cube_general, wrap_idx
    import numpy as onp

    q_locals, gp_locals, gm_locals = [], [], []
    idx_xs, idx_ys, idx_zs = [], [], []
    idx_x_los, idx_x_his, idx_y_los, idx_y_his, idx_z_los, idx_z_his = [], [], [], [], [], []
    for (lo_x, lo_y, lo_z) in chunk_origins:
        hi_x, hi_y, hi_z = lo_x + res_sub_core, lo_y + res_sub_core, lo_z + res_sub_core
        lo_x_b, hi_x_b = lo_x - buf_cells, hi_x + buf_cells
        lo_y_b, hi_y_b = lo_y - buf_cells, hi_y + buf_cells
        lo_z_b, hi_z_b = lo_z - buf_cells, hi_z + buf_cells
        q_l, gp_l, gm_l = extract_cube_general(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                               lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b)
        q_locals.append(onp.asarray(q_l)); gp_locals.append(onp.asarray(gp_l)); gm_locals.append(onp.asarray(gm_l))
        idx_xs.append(onp.asarray(wrap_idx(lo_x_b, hi_x_b, res_super)))
        idx_ys.append(onp.asarray(wrap_idx(lo_y_b, hi_y_b, res_super)))
        idx_zs.append(onp.asarray(wrap_idx(lo_z_b, hi_z_b, res_super)))
        idx_x_los.append((lo_x_b - 1) % res_super); idx_x_his.append(hi_x_b % res_super)
        idx_y_los.append((lo_y_b - 1) % res_super); idx_y_his.append(hi_y_b % res_super)
        idx_z_los.append((lo_z_b - 1) % res_super); idx_z_his.append(hi_z_b % res_super)

    return dict(
        q_local_batch=onp.stack(q_locals), gp_local_batch=onp.stack(gp_locals), gm_local_batch=onp.stack(gm_locals),
        idx_x_batch=onp.stack(idx_xs), idx_y_batch=onp.stack(idx_ys), idx_z_batch=onp.stack(idx_zs),
        idx_x_lo_batch=onp.asarray(idx_x_los), idx_x_hi_batch=onp.asarray(idx_x_his),
        idx_y_lo_batch=onp.asarray(idx_y_los), idx_y_hi_batch=onp.asarray(idx_y_his),
        idx_z_lo_batch=onp.asarray(idx_z_los), idx_z_hi_batch=onp.asarray(idx_z_his),
    )


def stack_batch_to_gpu(batch_cpu, gpu):
    """Uploads a CPU batch dict (from `extract_batch_to_cpu`) to GPU. Call ONLY after the
    grid-shaped source arrays have been freed (see that function's own docstring)."""
    return {k: jax.device_put(jnp.asarray(v), gpu) for k, v in batch_cpu.items()}


def run_batched_group(cosmo, batch, res_local, res_super, boxsize_super, ghost_tag,
                      chunk_size_local=None, chunk_size_full=None,
                      apply_zero_mode_projection=True):
    """Runs the full N_P-step BullFrog dynamics for a BATCH of chunks (all sharing res_local,
    which they always do at a fixed buffer width) via jax.vmap, using a precomputed/shared 2LPT
    ghost history (`ghost_tag`, built once via `build_2lpt_ghost_history.build_and_cache_2lpt_
    ghost_history` -- NOT batched, since it is identical for every chunk at a given step). Returns
    final positions, shape (n_chunks, n_part_local, 3)."""
    dtype = jnp.float64
    boxsize_local = res_local * bwt.DX
    shape_local = (res_local,) * 3
    n_part_local = batch["q_local_batch"].shape[1]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)

    def single_chunk_init(q_local, gp_local, gm_local):
        x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, bwt.A_INI)
        x, pi = x.astype(dtype), pi.astype(dtype)
        mesh0 = jnp.zeros(shape_local, dtype=dtype)
        delta0 = scatter(mesh0, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2,
                         chunk_size=chunk_size_local)
        phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
        return x, pi, phi, phi

    x_b, pi_b, phi_b, phi_prev_b = jax.vmap(single_chunk_init)(
        batch["q_local_batch"], batch["gp_local_batch"], batch["gm_local_batch"])

    def single_chunk_step(x, pi, phi, phi_prev, idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi,
                          idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi, phi_full_for_ghosts,
                          alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, m_n_val):
        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2, chunk_size=chunk_size_local)
        ghosts = {
            "x_lo": phi_full_for_ghosts[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_full_for_ghosts[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_full_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_full_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_full_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_full_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
        }
        delta_res_frozen = (delta_actual - jnp.mean(delta_actual)) if apply_zero_mode_projection \
            else delta_actual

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
                                  boxsize=boxsize_local, dtype_num=64, worder=2,
                                  chunk_size=chunk_size_local)
                          for ax in range(3)], axis=-1)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        return x1, pi1, phi_c, phi_prev_c

    for n in range(bwt.N_P):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        phi_2lpt_full_n = build_2lpt_ghost_history.load_2lpt_ghost(ghost_tag, n)

        step_fn = jax.vmap(
            lambda x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh:
                single_chunk_step(x, pi, phi, phi_prev, ix, iy, iz, ixl, ixh, iyl, iyh, izl, izh,
                                  phi_2lpt_full_n, alpha_n, beta_n, ddrift1_n, ddrift2_n,
                                  deta_n_val, m_n_val))
        x_b, pi_b, phi_b, phi_prev_b = step_fn(
            x_b, pi_b, phi_b, phi_prev_b,
            batch["idx_x_batch"], batch["idx_y_batch"], batch["idx_z_batch"],
            batch["idx_x_lo_batch"], batch["idx_x_hi_batch"],
            batch["idx_y_lo_batch"], batch["idx_y_hi_batch"],
            batch["idx_z_lo_batch"], batch["idx_z_hi_batch"])

    return x_b
