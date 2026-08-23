"""Root-cause ablation driver for the large (~30-45% P_ratio, ~0.1-0.4 in 1-r) discrepancy found
between the real ghost-mesh-decoupled open-boundary lightcone chunk
(`lightcone_run_chunk_512_decoupled.py`, buffer=100+inflow BC+coarse ghost+warmstart) and a plain
periodic reference using the SAME core kernels (`lightcone_512_periodic_ablation.py`).

Duplicates `lightcone_run_chunk_512_decoupled.py`'s dynamics loop (not editing that file, matching
this project's own established convention) with four independently toggleable mechanisms, so each
can be isolated one at a time against the SAME periodic-ablation baseline:

  use_periodic:      True -> buffer=0, literal periodic Laplacian (`hyppm.operators.
                      apply_laplacian`) + periodic scatter/gather, NO ghosts at all -- should
                      reduce to `driver.field_subcycle`'s own exact math
                      (`hyperbolic.step_no_projection`), i.e. mathematically the same substep
                      recursion `lightcone_512_periodic_ablation.run_no_split_lowmem` already uses.
                      This is the decisive sanity check: if this variant does NOT closely match
                      periodic-ablation, the bug is NOT in the buffer/ghost machinery at all.
  shell_width:        0 disables the particle-inflow BC.
  warmstart_step0/
  warmstart_per_step: 0/0 disables the open-BC warm-start relaxation entirely.
  ghost_source:       'coarse' (production default, RES_SUPER_GHOST=346 block-averaged) vs 'fine'
                      (RES_SUPER=692, no decimation) -- isolates ghost-mesh decoupling itself.
"""
import functools
import gc
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather
from hyppm import driver, forcesplit, hyperbolic
from hyppm.operators import gradient, apply_laplacian

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_extract_512 import (
    build_and_cache_super_box_ic, build_and_cache_ghost_super_box_ic,
    RES_SUPER, RES_SUPER_GHOST, RES_SUB_CORE, OFFSET, DX, DX_GHOST, A_INI, CACHE_DIR,
    BOXSIZE_SUPER_PHYSICAL,
)
from lightcone_run_chunk_buffered import (
    N_P, CS, cheap_cosmo, extract_cube_general_numpy,
)

BOXSIZE_CHUNK = 1000.0
BOXSIZE_SUPER = RES_SUPER * DX
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)

_GHOST_FACTOR = RES_SUPER // RES_SUPER_GHOST


def _fine_range_to_idx(lo_fine, hi_fine, res, factor):
    fine_idx = onp.arange(lo_fine, hi_fine)
    idx = (fine_idx // factor) % res
    return jnp.asarray(idx)


def _fine_single_to_idx(fine_idx_wrapped, res, factor):
    return int(fine_idx_wrapped // factor) % res


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8))
def _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                            n_part_full, res_ghost_mesh, boxsize_super, chunk_size_full):
    x_2lpt_full = q_full_flat + jnp.float32(D_mid) * gp_full_flat + jnp.float32(E_mid) * gm_full_flat
    mesh0_super = jnp.zeros((res_ghost_mesh,) * 3, dtype=jnp.float32)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_ghost_mesh, boxsize_super,
                              dtype_num=32, worder=2, chunk_size=chunk_size_full)
    return driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)


@jax.jit
def _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell, D_new, E_new, dEdD_new):
    x_2lpt_local_new = q_local + jnp.float32(D_new) * gp_local + jnp.float32(E_new) * gm_local
    pi_2lpt_local_new = gp_local + jnp.float32(dEdD_new) * gm_local
    x1_new = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
    pi1_new = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
    return x1_new, pi1_new


@functools.partial(jax.jit, static_argnums=(6, 7, 8, 9))
def _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local, n_part_local,
                            boxsize_local, chunk_size_local):
    pi1 = jnp.float32(alpha_n) * pi
    for ax in range(3):
        acc_ax = -gradient(phi, DX, axis=ax)
        A_ax = gather(acc_ax, x_mid, n_part_tot=n_part_local, res=res_local, boxsize=boxsize_local,
                      dtype_num=32, worder=2, chunk_size=chunk_size_local)
        pi1 = pi1.at[:, ax].add(jnp.float32(beta_n) * A_ax)
    x1 = x_mid + jnp.float32(ddrift2_n) * pi1
    return x1, pi1


def run_chunk_ablation(ix, iy, iz=0, buffer_mpc=100.0, use_periodic=False, shell_width=1,
                       warmstart_step0=1000, warmstart_per_step=0, ghost_source="coarse",
                       n_p=N_P, out_tag="ablation", force=False):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_res512_{out_tag}.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}) [{out_tag}]: already cached at {out_path}")
        return out_path

    t0 = time.time()
    a_end = 1.0  # corner chunk (0,0,0): r_min=0 -> a_end=1.0, matching every other script here
    print(f"=== chunk ({ix},{iy}) [{out_tag}]: use_periodic={use_periodic}, "
         f"buffer_mpc={buffer_mpc}, shell_width={shell_width}, "
         f"warmstart=({warmstart_step0},{warmstart_per_step}), ghost_source={ghost_source} ===",
         flush=True)

    if use_periodic:
        buffer_mpc = 0.0
    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])
    print(f"    ... buf_cells={buf_cells}, res_local={res_local}, boxsize_local={boxsize_local:.3f}",
         flush=True)

    t_ic0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float32)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float32)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float32)
    n_part_local = q_local.shape[0]
    del q_grid, gp_grid, gm_grid, q_local_np, gp_local_np, gm_local_np
    gc.collect()

    if not use_periodic:
        if ghost_source == "coarse":
            q_ghost_grid, gp_ghost_grid, gm_ghost_grid = build_and_cache_ghost_super_box_ic()
            res_ghost_mesh = RES_SUPER_GHOST
            ghost_factor = _GHOST_FACTOR
        elif ghost_source == "fine":
            q_ghost_grid, gp_ghost_grid, gm_ghost_grid = build_and_cache_super_box_ic()
            res_ghost_mesh = RES_SUPER
            ghost_factor = 1
        else:
            raise ValueError(ghost_source)
        q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
        gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
        gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
        n_part_full_ghost = q_full_flat.shape[0]
        del q_ghost_grid, gp_ghost_grid, gm_ghost_grid
        gc.collect()
        chunk_size_full_ghost = res_ghost_mesh ** 2
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}", flush=True)
    chunk_size_local = res_local  # exact divisor of res_local**3, regardless of factorization

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    D_i = jnp.float32(forcesplit.growth_D(cosmo, A_INI))
    E_i = jnp.float32(forcesplit.growth_E(cosmo, A_INI))
    dEdD_i = jnp.float32(cosmo.get_interpolated_property(A_INI, "a", "D2plusda") / cosmo.Dplusda(A_INI))
    x = q_local + D_i * gp_local + E_i * gm_local
    pi = gp_local + dEdD_i * gm_local

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float32)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=32, worder=2,
                     chunk_size=chunk_size_local)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float32)
    phi_prev = phi

    if shell_width > 0:
        shell_lo = shell_width * DX
        shell_hi = (res_local - shell_width) * DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    if not use_periodic:
        idx_x = _fine_range_to_idx(lo_x, hi_x, res_ghost_mesh, ghost_factor)
        idx_y = _fine_range_to_idx(lo_y, hi_y, res_ghost_mesh, ghost_factor)
        idx_z = _fine_range_to_idx(lo_z, hi_z, res_ghost_mesh, ghost_factor)
        idx_x_lo = _fine_single_to_idx(int((lo_x - 1) % RES_SUPER), res_ghost_mesh, ghost_factor)
        idx_x_hi = _fine_single_to_idx(int(hi_x % RES_SUPER), res_ghost_mesh, ghost_factor)
        idx_y_lo = _fine_single_to_idx(int((lo_y - 1) % RES_SUPER), res_ghost_mesh, ghost_factor)
        idx_y_hi = _fine_single_to_idx(int(hi_y % RES_SUPER), res_ghost_mesh, ghost_factor)
        idx_z_lo = _fine_single_to_idx(int((lo_z - 1) % RES_SUPER), res_ghost_mesh, ghost_factor)
        idx_z_hi = _fine_single_to_idx(int(hi_z % RES_SUPER), res_ghost_mesh, ghost_factor)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    from lightcone_geometry import build_lightcone_geometry
    from lightcone_selection import IncrementalLightconeSelector
    geo = build_lightcone_geometry()
    comoving_dist = geo["comoving_dist"]
    global_offset_np = onp.asarray(global_offset, dtype=onp.float64)
    sel_state = IncrementalLightconeSelector(A_INI, onp.asarray(x) + global_offset_np,
                                             comoving_dist, observer_pos=onp.zeros(3))
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + jnp.float32(ddrift1_n) * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float32)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=32, worder=2, chunk_size=chunk_size_local)
        delta_actual.block_until_ready()  # matches lightcone_run_chunk_512_decoupled.py's own
                                          # per-op sync points -- eager async dispatch without
                                          # these measurably increases peak memory at this
                                          # borderline-memory (231M particle) config (measured
                                          # this session: OOMs without, fits with).

        if use_periodic:
            ghosts = None
        else:
            phi_2lpt_full = _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid,
                                                    E_mid, n_part_full_ghost, res_ghost_mesh,
                                                    BOXSIZE_SUPER, chunk_size_full_ghost)
            phi_2lpt_full.block_until_ready()
            ghosts = {
                "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
            }
            jax.block_until_ready(ghosts)
            del phi_2lpt_full

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)
        delta_res_frozen.block_until_ready()
        del delta_actual
        deta_n_val_f32 = jnp.float32(deta_n_val)
        tau_f32 = jnp.float32(TAU)
        cs2_f32 = jnp.float32(CS ** 2)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            if use_periodic:
                lphi = apply_laplacian(phi_c, DX)
            else:
                lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * tau_f32 * deta_n_val_f32) * phi_prev_c
                  + cs2_f32 * deta_n_val_f32 ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * tau_f32 * deta_n_val_f32)
            return (phi_next, phi_c), None

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
            phi.block_until_ready()

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)
        phi.block_until_ready()

        x1, pi1 = _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                          n_part_local, boxsize_local, chunk_size_local)
        x1.block_until_ready()

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x1, pi1 = _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell,
                                            D_new, E_new, dEdD_new)
            x1.block_until_ready()

        x, pi = x1, pi1
        a_new_val = float(schedule["all_a"][n + 1])
        sel_state.update(a_new_val, onp.asarray(x) + global_offset_np)
        print(f"    ... step {n+1}/{n_p} done, m_n={m_n_val}, a={a_new_val:.4f}, "
             f"elapsed={time.time()-t1:.1f}s", flush=True)

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s (N_P={n_p}), final a={sel_state.prev_a}", flush=True)

    # Pure a=1 snapshot -- EVERY particle's state at the SAME final time, unlike the lightcone-
    # selected `pos_global` below (each particle frozen at its OWN shell-crossing epoch, which for
    # a corner-observer/whole-box-core chunk spans a WIDE range of a<1 for particles far from the
    # observer). This is the fair, apples-to-apples state to compare against a periodic/spectral
    # reference that has no lightcone selection at all.
    pos_raw_final = onp.asarray(x) + global_offset_np

    t_sel0 = time.time()
    sel = sel_state.finalize()
    pos_global = sel["pos_global"]
    crossed = sel["crossed"]
    t_sel = time.time() - t_sel0

    onp.savez_compressed(
        out_path, pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        pos_raw_final=pos_raw_final.astype(onp.float32),
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        use_periodic=use_periodic, shell_width=shell_width, warmstart_step0=warmstart_step0,
        warmstart_per_step=warmstart_per_step, ghost_source=ghost_source,
        a_end=a_end, n_p=n_p, wall_time_s=time.time() - t0,
        t_ic=t_ic, t_dyn=t_dyn, t_sel=t_sel, t_excl_ic=t_dyn + t_sel,
    )
    print(f"    ... saved to {out_path}, t_excl_ic={t_dyn+t_sel:.1f}s, "
         f"wall_total={time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return out_path


if __name__ == "__main__":
    import sys
    variant = sys.argv[1] if len(sys.argv) > 1 else "periodic_check"
    if variant == "periodic_check":
        run_chunk_ablation(0, 0, use_periodic=True, shell_width=0, warmstart_step0=0,
                           warmstart_per_step=0, out_tag="ablation_E_periodic", force=True)
    elif variant == "no_warmstart":
        # warmstart_step0=0 (a literal, clean ablation) reproducibly OOMs on this node/GPU EVEN
        # in the pristine, unmodified `lightcone_run_chunk_512_decoupled.py` (verified directly,
        # same 2.59GiB shortfall) -- a genuine allocator/memory-scheduling side effect of skipping
        # the warmstart scan entirely at this resolution, unrelated to this ablation driver's own
        # code. warmstart_step0=10 (1% of the production 1000) sidesteps this while keeping the
        # PHYSICS contribution of warmstart negligible if warmstart's own effect saturates fast
        # (as CLAUDE.md already documents for the 1000->3000/5000->20000 direction) -- a pragmatic
        # substitute, not the original clean ablation, flagged honestly.
        run_chunk_ablation(0, 0, use_periodic=False, buffer_mpc=100.0, shell_width=1,
                           warmstart_step0=10, warmstart_per_step=0, ghost_source="coarse",
                           out_tag="ablation_D_nowarmstart", force=True)
    elif variant == "fine_ghost":
        run_chunk_ablation(0, 0, use_periodic=False, buffer_mpc=100.0, shell_width=1,
                           warmstart_step0=1000, warmstart_per_step=0, ghost_source="fine",
                           out_tag="ablation_B_fineghost", force=True)
    elif variant == "no_inflow":
        run_chunk_ablation(0, 0, use_periodic=False, buffer_mpc=100.0, shell_width=0,
                           warmstart_step0=1000, warmstart_per_step=0, ghost_source="coarse",
                           out_tag="ablation_C_noinflow", force=True)
    else:
        raise ValueError(variant)
