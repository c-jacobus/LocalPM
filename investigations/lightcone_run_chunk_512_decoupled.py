"""Ghost-mesh-DECOUPLED variant of lightcone_run_chunk_512_fp32.py -- per explicit user request,
after establishing that NEITHER production-quality BC combination (buffer=150+inflow BC, nor the
reduced buffer=100+inflow BC) fits on a single 40GB GPU with the fine-ghost architecture (see
RESULTS.md's "RES_SUB_CORE=512 with production BCs" section for the full derivation of that
result). This file applies the SAME ghost-mesh decoupling technique already validated in
lightcone4_extract.py/lightcone4_run_chunk.py (built for a different resolution/purpose there --
avoiding a ~72GB wall at RES_SUPER=1024) to THIS config: the ghost/boundary potential channel is a
genuinely smooth, perturbative (2LPT-order) long-range field, so it does not need the fine
RES_SUPER=692 resolution -- sourcing it from the coarser, block-averaged RES_SUPER_GHOST=346 mesh
(lightcone_extract_512.build_and_cache_ghost_super_box_ic, an EXACT coarse-graining of the SAME
realization, not an independent lower-res draw -- see that module's docstring) cuts the
buffer-independent full-flat ghost arrays from ~11.93GB to ~1.49GB (factor=2 decimation, matching
lightcone4's own choice) and phi_2lpt_full from ~1.33GB to ~0.17GB -- ~11.6GB of savings, comfortably
more than the 3.30GiB (buffer=150) and 5.17GiB (buffer=100) shortfalls measured with the fine-ghost
architecture.

Local dynamics (per-chunk state/mesh arrays, extraction, substep scan, gather-kick-drift, inflow
BC) are COMPLETELY UNCHANGED from lightcone_run_chunk_512_fp32.py -- still fine RES_SUPER
resolution; only the ghost SOURCE and the ghost-face index lookup change. Kept as a separate file
(not an edit to lightcone_run_chunk_512_fp32.py) so the existing, already-validated buffer=50/
no-inflow-BC capacity result remains reproducible unchanged from its own file.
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
from hyppm.operators import gradient

from buffer_width_test import apply_laplacian_open_xyz
from lightcone_geometry import build_lightcone_geometry
from lightcone_selection import IncrementalLightconeSelector
from lightcone_extract_512 import (
    build_and_cache_super_box_ic, build_and_cache_ghost_super_box_ic,
    RES_SUPER, RES_SUPER_GHOST, RES_SUB_CORE, OFFSET, DX, DX_GHOST, A_INI, CACHE_DIR,
    BOXSIZE_SUPER_PHYSICAL,
)
from lightcone_run_chunk_buffered import (
    N_P, CS, SHELL_WIDTH_DEFAULT, cheap_cosmo, extract_cube_general_numpy,
)

BOXSIZE_CHUNK = 1000.0
BUFFER_MPC_512 = 150.0   # the TRUE production default -- ghost decoupling exists specifically to
                        # make this (not a reduced/capacity-only value) fit
BOXSIZE_SUPER = RES_SUPER * DX
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
# NOT `RES_SUPER_GHOST**3 // 64` -- measured directly to fail: 346=2*173 (173 prime), so 346^3 is
# only divisible by 8, not 64 (unlike RES_SUPER=692=4*173, divisible by 64) -- the same
# exact-divisor lesson already learned once this session for the LOCAL chunk_size, re-learned here
# for the GHOST one. `RES_SUPER_GHOST**2` always divides `RES_SUPER_GHOST**3` exactly, regardless
# of prime factorization.
CHUNK_SIZE_FULL_GHOST = RES_SUPER_GHOST ** 2

_GHOST_FACTOR = RES_SUPER // RES_SUPER_GHOST
assert RES_SUPER % RES_SUPER_GHOST == 0


def _fine_range_to_ghost_idx(lo_fine, hi_fine):
    """Map a FINE (RES_SUPER-resolution) index range [lo_fine,hi_fine) to the coarser ghost mesh's
    own index array of the SAME length, via exact floor-division matching
    lightcone_extract_512._block_average's own grouping exactly (fine indices
    [g*factor,(g+1)*factor) -> ghost cell g). Identical logic to lightcone4_run_chunk.py's own
    _fine_range_to_ghost_idx (including that file's own round-half-to-even bugfix -- floor
    division, NOT round(phys_pos/DX_GHOST), which mis-assigns roughly half the boundary lookups)."""
    fine_idx = onp.arange(lo_fine, hi_fine)
    ghost_idx = (fine_idx // _GHOST_FACTOR) % RES_SUPER_GHOST
    return jnp.asarray(ghost_idx)


def _fine_single_to_ghost_idx(fine_idx_wrapped):
    """Same mapping as `_fine_range_to_ghost_idx`, for a single already-wrapped fine index."""
    return int(fine_idx_wrapped // _GHOST_FACTOR) % RES_SUPER_GHOST


def chunk_size_for(res_local):
    # see lightcone_run_chunk_512_fp32.py's own identical comment -- must exactly divide
    # res_local**3; `res_local` itself always does, regardless of prime factorization.
    return res_local

WARMSTART_PER_STEP_FAST = 0
WARMSTART_STEP0_FAST = 1000


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8))
def _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                            n_part_full, res_super_ghost, boxsize_super, chunk_size_full):
    x_2lpt_full = q_full_flat + jnp.float32(D_mid) * gp_full_flat + jnp.float32(E_mid) * gm_full_flat
    mesh0_super = jnp.zeros((res_super_ghost,) * 3, dtype=jnp.float32)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super_ghost, boxsize_super,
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


def run_chunk_512_decoupled(ix, iy, buffer_mpc=BUFFER_MPC_512, n_p=N_P, iz=0,
                            shell_width=SHELL_WIDTH_DEFAULT, force=False,
                            warmstart_step0=WARMSTART_STEP0_FAST,
                            warmstart_per_step=WARMSTART_PER_STEP_FAST, out_tag="res512_decoupled"):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_{out_tag}.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}) [{out_tag}]: already cached at {out_path}")
        return out_path

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    r_max = float(onp.linalg.norm(core_offset + BOXSIZE_CHUNK))
    z_near = float(r_to_z(r_min))
    z_far = float(r_to_z(r_max))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}) [res512_decoupled, b={buffer_mpc} Mpc/h]: a_end={a_end:.6f}, "
         f"RES_SUB_CORE={RES_SUB_CORE}, RES_SUPER_GHOST={RES_SUPER_GHOST}, TAU={TAU:.6e} ===")

    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])
    print(f"    ... buf_cells={buf_cells}, res_local={res_local}, boxsize_local={boxsize_local:.3f}")

    t_ic0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float32)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float32)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float32)
    n_part_local = q_local.shape[0]
    del q_grid, gp_grid, gm_grid, q_local_np, gp_local_np, gm_local_np  # fine host arrays -- only
                                                                        # needed for extraction
                                                                        # above; never sent to GPU
                                                                        # (that's the whole point)
    gc.collect()

    q_grid_ghost, gp_grid_ghost, gm_grid_ghost = build_and_cache_ghost_super_box_ic()
    q_full_flat = jnp.asarray(q_grid_ghost.reshape(-1, 3), dtype=jnp.float32)
    gp_full_flat = jnp.asarray(gp_grid_ghost.reshape(-1, 3), dtype=jnp.float32)
    gm_full_flat = jnp.asarray(gm_grid_ghost.reshape(-1, 3), dtype=jnp.float32)
    n_part_full_ghost = q_full_flat.shape[0]
    del q_grid_ghost, gp_grid_ghost, gm_grid_ghost
    gc.collect()
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}, "
         f"n_part_full_ghost={n_part_full_ghost}")
    chunk_size_local = chunk_size_for(res_local)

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

    # Ghost face indices mapped onto the COARSER RES_SUPER_GHOST mesh (see module docstring),
    # NOT the fine RES_SUPER one -- this is the one structural change vs lightcone_run_chunk_512_
    # fp32.py's own idx_x/idx_y/idx_z (which used wrap_idx_np directly on the fine grid).
    idx_x = _fine_range_to_ghost_idx(lo_x, hi_x)
    idx_y = _fine_range_to_ghost_idx(lo_y, hi_y)
    idx_z = _fine_range_to_ghost_idx(lo_z, hi_z)
    idx_x_lo = _fine_single_to_ghost_idx(int((lo_x - 1) % RES_SUPER))
    idx_x_hi = _fine_single_to_ghost_idx(int(hi_x % RES_SUPER))
    idx_y_lo = _fine_single_to_ghost_idx(int((lo_y - 1) % RES_SUPER))
    idx_y_hi = _fine_single_to_ghost_idx(int(hi_y % RES_SUPER))
    idx_z_lo = _fine_single_to_ghost_idx(int((lo_z - 1) % RES_SUPER))
    idx_z_hi = _fine_single_to_ghost_idx(int(hi_z % RES_SUPER))

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    global_offset_np = onp.asarray(global_offset, dtype=onp.float64)
    sel_state = IncrementalLightconeSelector(A_INI, onp.asarray(x) + global_offset_np,
                                             comoving_dist, observer_pos=onp.zeros(3))
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        _ts = time.time()
        x_mid = x + jnp.float32(ddrift1_n) * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float32)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=32, worder=2, chunk_size=chunk_size_local)
        delta_actual.block_until_ready()
        print(f"        [diag] n={n} delta_actual scatter: {time.time()-_ts:.2f}s", flush=True); _ts = time.time()

        phi_2lpt_full = _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                               n_part_full_ghost, RES_SUPER_GHOST, BOXSIZE_SUPER,
                                               CHUNK_SIZE_FULL_GHOST)
        phi_2lpt_full.block_until_ready()
        print(f"        [diag] n={n} ghost phi compute: {time.time()-_ts:.2f}s", flush=True); _ts = time.time()
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }
        jax.block_until_ready(ghosts)
        print(f"        [diag] n={n} ghost face slicing: {time.time()-_ts:.2f}s", flush=True); _ts = time.time()
        del phi_2lpt_full

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)
        delta_res_frozen.block_until_ready()
        print(f"        [diag] n={n} delta_res_frozen (m_n={m_n_val}): {time.time()-_ts:.2f}s", flush=True); _ts = time.time()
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

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
            phi.block_until_ready()
            print(f"        [diag] n={n} warmstart scan (extra={extra}): {time.time()-_ts:.2f}s", flush=True); _ts = time.time()

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)
        phi.block_until_ready()
        print(f"        [diag] n={n} main scan (m_n={m_n_val}): {time.time()-_ts:.2f}s", flush=True); _ts = time.time()

        x1, pi1 = _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                          n_part_local, boxsize_local, chunk_size_local)
        x1.block_until_ready()
        print(f"        [diag] n={n} gather_kick_drift: {time.time()-_ts:.2f}s", flush=True); _ts = time.time()

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x1, pi1 = _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell,
                                            D_new, E_new, dEdD_new)
            x1.block_until_ready()
            print(f"        [diag] n={n} inflow_bc: {time.time()-_ts:.2f}s", flush=True); _ts = time.time()

        x, pi = x1, pi1
        a_new_val = float(schedule["all_a"][n + 1])
        sel_state.update(a_new_val, onp.asarray(x) + global_offset_np)
        print(f"        [diag] n={n} selector update: {time.time()-_ts:.2f}s", flush=True)
        print(f"    ... step {n+1}/{n_p} done, m_n={m_n_val}, a={a_new_val:.4f}, "
             f"elapsed={time.time()-t1:.1f}s", flush=True)

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s (N_P={n_p}), final a={sel_state.prev_a}")

    t_sel0 = time.time()
    sel = sel_state.finalize()
    pos_global = sel["pos_global"]
    z_cross = sel["z_cross"]
    crossed = sel["crossed"]
    t_sel = time.time() - t_sel0
    print(f"    ... selection {t_sel:.1f}s")

    onp.savez_compressed(
        out_path, pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        r_min=r_min, r_max=r_max, z_near=z_near, z_far=z_far, a_end=a_end,
        n_p=n_p, wall_time_s=time.time() - t0,
        t_ic=t_ic, t_dyn=t_dyn, t_sel=t_sel,
        t_excl_ic=t_dyn + t_sel,
    )
    print(f"    ... saved to {out_path}, t_excl_ic={t_dyn+t_sel:.1f}s, wall_total={time.time()-t0:.1f}s")
    return out_path


if __name__ == "__main__":
    import sys
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    run_chunk_512_decoupled(ix, iy, force=True)
    print("DONE")
