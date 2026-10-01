"""Abacus-cosmology adaptation of `lightcone_512_tiled_subchunk.py`. Reuses
`lightcone_512_chunk_ablation.py`'s own cosmology-agnostic numerical helpers (ghost computation,
inflow BC, gather-kick-drift) UNMODIFIED -- only the cosmology (Abacus's own, for the schedule/
growth-factor lookups) and the IC source (`abacus_tiled_extract`, Abacus cosmology) differ from
the lightcone version. Uniform a_end matching Abacus's own real z_final=0.1 (NOT z=0 -- a real bug
caught before the full run, see Z_FINAL/A_END below) for every sub-chunk; no lightcone onion-shell
selection (this is an architecture/accuracy test against real Abacus data, not a lightcone build).
"""
import gc
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj import DiscoDJ
from discodj.core.scatter_and_gather import scatter
from hyppm import driver, forcesplit, hyperbolic

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_512_chunk_ablation import (
    _compute_ghost_phi_fp32, _apply_inflow_bc_fp32, _gather_kick_drift_fp32,
    _fine_range_to_idx, _fine_single_to_idx,
)
from lightcone_run_chunk_buffered import extract_cube_general_numpy
from abacus_tiled_extract import (
    build_and_cache_super_box_ic, build_and_cache_ghost_super_box_ic,
    RES_SUPER, RES_SUPER_GHOST, RES_SUB_CHUNK, OFFSET, BUF_CELLS, DX, A_INI,
    BOXSIZE_SUPER, CACHE_DIR, COSMO_KWARGS,
)

CS = 1.0


def cheap_cosmo():
    """Abacus-cosmology version of lightcone_run_chunk_buffered.cheap_cosmo -- boxsize argument
    here is irrelevant to growth-factor physics (only used to construct a throwaway DiscoDJ
    instance for its .cosmo attribute's timetables)."""
    return DiscoDJ(dim=3, res=4, boxsize=1000.0, cosmo=COSMO_KWARGS,
                   precision="double").with_timetables().cosmo


K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
_GHOST_FACTOR = RES_SUPER // RES_SUPER_GHOST
N_P_RUN = 16
WARMSTART_STEP0 = 1000
WARMSTART_PER_STEP = 0
SHELL_WIDTH = 10
CHUNK_SIZE_FULL_GHOST = RES_SUPER_GHOST ** 2

# Z_FINAL=0.2 (NOT 1.0/z=0, and NOT 0.1 either!) -- per direct user correction: Abacus's own
# `field_rv_A` matter-field product (needed for a from-scratch density reduction, per
# `abacus_density_reduction.py`'s own already-validated 68-slab methodology) does NOT exist at
# z=0.1, only `halo_rv_A` does there. z=0.2 is the redshift this project's own reduction pipeline
# is validated against Abacus's own precomputed spectrum to ~1-2% (CLAUDE.md, "Abacus harness,
# Step 1 prerequisite"). The lightcone pipeline this file is adapted from used a_end=1.0
# unconditionally (comparison was against a periodic/spectral reference at the SAME a_end) --
# that convention does NOT carry over here either way.
Z_FINAL = 0.2
A_END = 1.0 / (1.0 + Z_FINAL)


def run_subchunk(ix, iy, iz=0, out_tag=None, force=False, shell_width=SHELL_WIDTH):
    out_tag = out_tag or f"{ix}_{iy}_{iz}"
    out_path = CACHE_DIR / f"subchunk_{out_tag}.npz"
    if out_path.exists() and not force:
        print(f"sub-chunk ({ix},{iy},{iz}): already cached at {out_path}", flush=True)
        return out_path

    t0 = time.time()
    lo_x, hi_x = OFFSET + ix * RES_SUB_CHUNK - BUF_CELLS, OFFSET + (ix + 1) * RES_SUB_CHUNK + BUF_CELLS
    lo_y, hi_y = OFFSET + iy * RES_SUB_CHUNK - BUF_CELLS, OFFSET + (iy + 1) * RES_SUB_CHUNK + BUF_CELLS
    lo_z, hi_z = OFFSET + iz * RES_SUB_CHUNK - BUF_CELLS, OFFSET + (iz + 1) * RES_SUB_CHUNK + BUF_CELLS
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])
    print(f"=== Abacus sub-chunk ({ix},{iy},{iz}) [{out_tag}]: res_local={res_local}, "
         f"boxsize_local={boxsize_local:.3f}, TAU={TAU:.6e} ===", flush=True)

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

    q_ghost_grid, gp_ghost_grid, gm_ghost_grid = build_and_cache_ghost_super_box_ic()
    q_full_flat = jnp.asarray(q_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_full_flat = jnp.asarray(gp_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_full_flat = jnp.asarray(gm_ghost_grid.reshape(-1, 3), dtype=jnp.float32)
    n_part_full_ghost = q_full_flat.shape[0]
    del q_ghost_grid, gp_ghost_grid, gm_ghost_grid
    gc.collect()
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}", flush=True)
    chunk_size_local = res_local

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, A_END, N_P_RUN, dtype_num=64)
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

    shell_lo = shell_width * DX
    shell_hi = (res_local - shell_width) * DX
    in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)

    idx_x = _fine_range_to_idx(lo_x, hi_x, RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_y = _fine_range_to_idx(lo_y, hi_y, RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_z = _fine_range_to_idx(lo_z, hi_z, RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_x_lo = _fine_single_to_idx(int((lo_x - 1) % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_x_hi = _fine_single_to_idx(int(hi_x % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_y_lo = _fine_single_to_idx(int((lo_y - 1) % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_y_hi = _fine_single_to_idx(int(hi_y % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_z_lo = _fine_single_to_idx(int((lo_z - 1) % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)
    idx_z_hi = _fine_single_to_idx(int(hi_z % RES_SUPER), RES_SUPER_GHOST, _GHOST_FACTOR)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    t1 = time.time()
    for n in range(N_P_RUN):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + jnp.float32(ddrift1_n) * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float32)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=32, worder=2, chunk_size=chunk_size_local)
        delta_actual.block_until_ready()

        phi_2lpt_full = _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                                n_part_full_ghost, RES_SUPER_GHOST, BOXSIZE_SUPER,
                                                CHUNK_SIZE_FULL_GHOST)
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
            lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * tau_f32 * deta_n_val_f32) * phi_prev_c
                  + cs2_f32 * deta_n_val_f32 ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * tau_f32 * deta_n_val_f32)
            return (phi_next, phi_c), None

        extra = WARMSTART_STEP0 if n == 0 else WARMSTART_PER_STEP
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
            phi.block_until_ready()

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)
        phi.block_until_ready()

        x1, pi1 = _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                          n_part_local, boxsize_local, chunk_size_local)
        x1.block_until_ready()

        a_new = float(schedule["all_a"][n + 1])
        D_new = float(schedule["all_D"][n + 1])
        E_new = forcesplit.growth_E(cosmo, a_new)
        dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda") / cosmo.Dplusda(a_new))
        x1, pi1 = _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell,
                                        D_new, E_new, dEdD_new)
        x1.block_until_ready()

        x, pi = x1, pi1
        print(f"    ... step {n+1}/{N_P_RUN} done, m_n={m_n_val}, a={a_new:.4f}, "
             f"elapsed={time.time()-t1:.1f}s", flush=True)

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s", flush=True)

    pos_raw_final = onp.asarray(x) + onp.asarray(global_offset, dtype=onp.float64)
    onp.savez_compressed(
        out_path, pos_raw_final=pos_raw_final.astype(onp.float32),
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, res_local=res_local, buf_cells=BUF_CELLS,
        res_sub_chunk=RES_SUB_CHUNK, n_p=N_P_RUN,
        wall_time_s=time.time() - t0, t_ic=t_ic, t_dyn=t_dyn,
    )
    print(f"    ... saved to {out_path}, wall_total={time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
    return out_path


if __name__ == "__main__":
    import sys
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    iz = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    shell_width = int(sys.argv[4]) if len(sys.argv) > 4 else SHELL_WIDTH
    out_tag = sys.argv[5] if len(sys.argv) > 5 else None
    run_subchunk(ix, iy, iz, out_tag=out_tag, force=True, shell_width=shell_width)
