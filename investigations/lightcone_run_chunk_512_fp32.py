"""float32 variant of lightcone_run_chunk_512.py, needed purely for MEMORY CAPACITY at
RES_SUB_CORE=512 -- direct measurement (see RESULTS.md's newest section) found the naive float64
pipeline needs ~73.8GB even for a SINGLE (N=1) chunk (state arrays x/pi/q_local/gp_local/gm_local
at this chunk's own res_local~614-666 are the dominant, previously-uncounted cost -- my first
estimate only tallied the super-box ghost arrays and missed these), far beyond a 40GB GPU. float32
halves every large array, bringing the total to ~31.8GB at buffer_mpc=100 (reduced from this
project's own 150 Mpc/h default, ALSO purely for capacity headroom here) -- fits with a real (if
modest) margin. This is a deliberate, explicitly-flagged precision tradeoff made SPECIFICALLY to
answer "what is the maximum achievable volume/resolution" -- it is NOT a claim that float32 is
validated for this project's own established accuracy/reversibility non-negotiables (see CLAUDE.md
"Non-negotiables"; float32 reversibility was separately measured elsewhere in this project's
history at ~3e-7 per single step, a genuine but different question from the capacity question
this file exists to answer).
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
    build_and_cache_super_box_ic, RES_SUPER, RES_SUB_CORE, OFFSET, DX, A_INI, CACHE_DIR,
    BOXSIZE_SUPER_PHYSICAL,
)
from lightcone_run_chunk_buffered import (
    N_P, CS, SHELL_WIDTH_DEFAULT, cheap_cosmo, extract_cube_general_numpy, wrap_idx_np,
)

BOXSIZE_CHUNK = 1000.0
BUFFER_MPC_512 = 100.0   # reduced from this project's own 150 Mpc/h default -- capacity headroom
                        # for this resolution, not an accuracy statement (see module docstring)
BOXSIZE_SUPER = RES_SUPER * DX
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
CHUNK_SIZE_FULL = (RES_SUPER ** 3) // 64


def chunk_size_for(res_local):
    # must EXACTLY divide n_part_local=res_local**3 (scatter_or_gather_core reshapes into
    # (n_chunks, chunk_size, ...) and errors if it doesn't evenly divide) -- `res_local` itself
    # always divides res_local**3 exactly (giving res_local**2 chunks of that size), regardless of
    # res_local's own prime factorization. Deliberately the SMALLEST safe choice (not res_local**2,
    # used earlier at buffer=50) -- at buffer=100/150 the base per-chunk footprint alone (state
    # arrays + full-flat ghost arrays + mesh temporaries) is already within a few GB of the 40GB
    # ceiling, so minimizing chunked-op scratch (this project's own established "chunk_size affects
    # only memory, never speed" lever) is the only remaining knob that doesn't touch accuracy.
    return res_local

WARMSTART_PER_STEP_FAST = 0
WARMSTART_STEP0_FAST = 1000


@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8))
def _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                            n_part_full, res_super, boxsize_super, chunk_size_full):
    x_2lpt_full = q_full_flat + jnp.float32(D_mid) * gp_full_flat + jnp.float32(E_mid) * gm_full_flat
    mesh0_super = jnp.zeros((res_super,) * 3, dtype=jnp.float32)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                              dtype_num=32, worder=2, chunk_size=chunk_size_full)
    return driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)


@jax.jit
def _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell, D_new, E_new, dEdD_new):
    # JIT-wrapped, not eager: at n_part_local~3e8 (production buffer=150 config), the EAGER version
    # of this block was the exact mechanism that OOM'd earlier at a much smaller buffer (unfused
    # temporaries for x_2lpt_local_new/pi_2lpt_local_new/both jnp.where results, ~4 distinct
    # n_part_local-sized arrays alive at once instead of one fused kernel) -- see module docstring.
    x_2lpt_local_new = q_local + jnp.float32(D_new) * gp_local + jnp.float32(E_new) * gm_local
    pi_2lpt_local_new = gp_local + jnp.float32(dEdD_new) * gm_local
    x1_new = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
    pi1_new = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
    return x1_new, pi1_new


@functools.partial(jax.jit, static_argnums=(6, 7, 8, 9))
def _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local, n_part_local,
                            boxsize_local, chunk_size_local):
    # chunk_size needed here -- an unchunked gather() over n_part_local~2e8 particles hits a real
    # XLA autotuning failure ("No valid config found") on this backend at this scale, not an OOM
    # (see module docstring / RESULTS.md). This project's own established chunk_size lever
    # (affects only memory/kernel launch shape, never the math -- CLAUDE.md's "Single-GPU capacity"
    # survey) sidesteps it. NOT jnp.stack([gather(...) for ax in range(3)], axis=-1) -- measured
    # directly to OOM at this scale (2.59GiB short, chunk_size-INDEPENDENT, since it's the final
    # (n_part,3) output's own size, not per-call scratch): accumulate into pi1 axis-by-axis instead,
    # so only one (n_part,) gather result needs to be live at a time, never all 3 stacked at once.
    pi1 = jnp.float32(alpha_n) * pi
    for ax in range(3):
        acc_ax = -gradient(phi, DX, axis=ax)
        A_ax = gather(acc_ax, x_mid, n_part_tot=n_part_local, res=res_local, boxsize=boxsize_local,
                      dtype_num=32, worder=2, chunk_size=chunk_size_local)
        pi1 = pi1.at[:, ax].add(jnp.float32(beta_n) * A_ax)
    x1 = x_mid + jnp.float32(ddrift2_n) * pi1
    return x1, pi1


def run_chunk_512_fp32(ix, iy, buffer_mpc=BUFFER_MPC_512, n_p=N_P, iz=0,
                       shell_width=SHELL_WIDTH_DEFAULT, force=False,
                       warmstart_step0=WARMSTART_STEP0_FAST,
                       warmstart_per_step=WARMSTART_PER_STEP_FAST, out_tag="res512_fp32"):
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
    print(f"=== chunk ({ix},{iy}) [res512_fp32, b={buffer_mpc} Mpc/h]: a_end={a_end:.6f}, "
         f"RES_SUB_CORE={RES_SUB_CORE}, TAU={TAU:.6e} ===")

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

    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float32)
    n_part_full = q_full_flat.shape[0]
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}, "
         f"n_part_full={n_part_full}")
    chunk_size_local = chunk_size_for(res_local)

    # the host-numpy copies (~37GB at this scale) are no longer needed once the JAX/GPU copies
    # above exist -- freeing them now buys headroom for the position-history accumulation below
    del q_grid, gp_grid, gm_grid, q_local_np, gp_local_np, gm_local_np
    gc.collect()

    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    # NOT driver.initial_state directly: D_i/E_i come back as float64 scalars (jax_enable_x64=True
    # at module scope), and multiplying those against the float32 q_local/gp_local/gm_local arrays
    # silently promotes the WHOLE (n_part_local,3) computation to float64 -- a real, measured OOM
    # at this particle count (~4.3GB temporaries vs the intended ~2.15GB float32 ones). Replicate
    # forcesplit.psi_2lpt's own formula locally with explicit float32 casts instead.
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

    idx_x = wrap_idx_np(lo_x, hi_x, RES_SUPER)
    idx_y = wrap_idx_np(lo_y, hi_y, RES_SUPER)
    idx_z = wrap_idx_np(lo_z, hi_z, RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RES_SUPER), int(hi_x % RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RES_SUPER), int(hi_y % RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RES_SUPER), int(hi_z % RES_SUPER)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    # streaming selection state (IncrementalLightconeSelector), NOT a_history/pos_history lists:
    # at n_part_local~1.8e8, materializing all 17 snapshots at once (either as a float32 list or,
    # worse, select_lightcone_shell's own float64 stack+temporaries) needs ~125-160GB of host RAM
    # -- measured directly to silently OOM-kill this process (no Python traceback) even though the
    # SLURM job's cgroup budget is ~224GB, once combined with everything else already resident.
    # The streaming selector holds only the current and previous snapshot (verified bit-identical
    # to the batch select_lightcone_shell on a synthetic case first -- see lightcone_selection.py).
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

        phi_2lpt_full = _compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                               n_part_full, RES_SUPER, BOXSIZE_SUPER, CHUNK_SIZE_FULL)
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }
        del phi_2lpt_full  # only the 6 small face slices above are needed from here on -- the full
                          # RES_SUPER^3 array (1.3GB) has no reason to stay resident through the
                          # substep scan and the memory-tight gather-kick-drift call that follows

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)
        del delta_actual  # superseded by delta_res_frozen; freeing early buys headroom for the
                         # tight gather-kick-drift call later in this same iteration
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

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        x1, pi1 = _gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                          n_part_local, boxsize_local, chunk_size_local)

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x1, pi1 = _apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell,
                                            D_new, E_new, dEdD_new)

        x, pi = x1, pi1
        a_new_val = float(schedule["all_a"][n + 1])
        sel_state.update(a_new_val, onp.asarray(x) + global_offset_np)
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
    run_chunk_512_fp32(ix, iy, force=True)
    print("DONE")
