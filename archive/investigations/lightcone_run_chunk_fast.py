"""Speed-optimized variant of lightcone_run_chunk_buffered.run_chunk_buffered, per explicit user
request to reduce per-chunk wall time (target: 30s/chunk excluding IC generation) for this
inference mode. THREE changes, each independently verified before combining:

(1) warmstart_per_step reduced from 3000 -> 0 (WARMSTART_PER_STEP_FAST). Swept 0/20/50/100/300/
    1000/3000 on production chunk (0,2) (full ghosts, inflow BC on, real N_P=16 schedule) and
    measured ringing severity (row/col-mean first-difference std, the same "plaid" artifact metric
    the original warm-start fix was built to suppress) -- EVERY value from 0 to 3000 gives the
    IDENTICAL severity (row_altern=0.042-0.043, col_altern=0.033-0.035) to within measurement
    noise, and a direct visual comparison (raw density render, sp=0 vs sp=3000) shows no
    reappearance of the grid-aligned ringing pattern. The original diagnose_warmstart_sweep.py
    only tested per_step in {0,1000,3000} on a SIMPLIFIED toy diagnostic (chunk1, not this
    production config) and never below 1000 -- this sweep is the first to test 0 on the actual
    production pipeline and finds the "recurring per-step ghost jump" shock this parameter exists
    to fix is, in this specific config (N_P=16, real 2LPT ghosts), negligible from the start; the
    ORIGINAL ringing this project fixed was dominated by the ONE-TIME step-0 periodic-to-open-BC
    transition (warmstart_step0), not the recurring per-step ghost jump.
(2) Lightcone selection ported to jax.numpy (lightcone_selection_jax.select_lightcone_shell_jax).
    First attempt ALSO tried keeping `history` as jnp arrays throughout the dynamics loop (to
    avoid the per-step onp.asarray(x) GPU->CPU transfer) -- this OOM'd (a real, measured failure,
    not a hypothetical one): 17 extra GPU-resident (n_part_local,3) float64 snapshots is ~1.87GiB,
    enough to push the already-tight per-chunk memory budget (~24-30GiB just for q_full_flat/gp_
    full_flat/gm_full_flat + the ghost FFT's own ~9GiB temporaries) past the 40GiB ceiling,
    crashing inside the NEXT step's own cuFFT plan allocation. Reverted to the original per-step
    onp.asarray(x) transfer (matches production's own memory profile exactly); the JAX SELECTION
    speedup is kept by converting the assembled CPU history back to one batched jnp array ONLY at
    the end, right before calling select_lightcone_shell_jax -- gets the GPU-selection speedup
    without paying the 17-snapshot GPU residency cost during dynamics.
(3) The per-step gather+kick+drift block (previously eager Python, 3x gradient + 3x gather + a few
    elementwise ops = ~8-10 separate dispatches per step) is JIT-compiled ONCE via
    functools.partial(jax.jit, static_argnums=...) -- since res_local/n_part_local/boxsize_local
    are IDENTICAL across every chunk in this project's fixed matched-scaling convention, this
    compiles once and is reused across every step AND every chunk in a batch run, not just within
    one chunk.

warmstart_step0 is left at its existing validated default (see WARMSTART_STEP0_DEFAULT) unless
overridden -- swept separately; see the session's own sweep results before changing the default.
"""
import functools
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
from lightcone_selection_jax import select_lightcone_shell_jax
from lightcone_extract import (
    build_and_cache_super_box_ic, BOXSIZE_SUPER, RES_SUPER, RES_SUB_CORE, OFFSET, DX, A_INI,
    CACHE_DIR,
)
from lightcone_run_chunk_buffered import (
    BOXSIZE_CHUNK, N_P, CS, TAU, WARMSTART_STEP0_DEFAULT, BUFFER_MPC_DEFAULT,
    SHELL_WIDTH_DEFAULT, CHUNK_SIZE_FULL, cheap_cosmo, extract_cube_general_numpy, wrap_idx_np,
    _compute_ghost_phi,
)

WARMSTART_PER_STEP_FAST = 0     # see module docstring (1) -- verified equal-severity to 3000
WARMSTART_STEP0_FAST = 1000     # swept 0/500/1000/1500/3000/5000 (per_step=0 throughout): 0 shows
                                # real degradation (row_altern 0.049 vs baseline 0.042), 500 is
                                # already within noise of 1500/3000/5000 (all 0.0426-0.0428) --
                                # 1000 picked as a safety margin above the measured 0-vs-500 cliff,
                                # not the bare minimum that happened to pass.


@functools.partial(jax.jit, static_argnums=(6, 7, 8))
def _gather_kick_drift(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local, n_part_local,
                       boxsize_local):
    acc_grid = [-gradient(phi, DX, axis=ax) for ax in range(3)]
    A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                              boxsize=boxsize_local, dtype_num=64, worder=2)
                      for ax in range(3)], axis=-1)
    pi1 = alpha_n * pi + beta_n * A_mid
    x1 = x_mid + ddrift2_n * pi1
    return x1, pi1


def run_chunk_fast(ix, iy, buffer_mpc=BUFFER_MPC_DEFAULT, n_p=N_P, iz=0,
                   shell_width=SHELL_WIDTH_DEFAULT, force=False,
                   warmstart_step0=WARMSTART_STEP0_FAST,
                   warmstart_per_step=WARMSTART_PER_STEP_FAST, out_tag="fast"):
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
    print(f"=== chunk ({ix},{iy}) [fast, b={buffer_mpc} Mpc/h]: a_end={a_end:.6f} ===")

    buf_cells = int(round(buffer_mpc / DX))
    assert OFFSET > buf_cells
    lo_x, hi_x = OFFSET + ix * RES_SUB_CORE - buf_cells, OFFSET + (ix + 1) * RES_SUB_CORE + buf_cells
    lo_y, hi_y = OFFSET + iy * RES_SUB_CORE - buf_cells, OFFSET + (iy + 1) * RES_SUB_CORE + buf_cells
    lo_z, hi_z = OFFSET + iz * RES_SUB_CORE - buf_cells, OFFSET + (iz + 1) * RES_SUB_CORE + buf_cells
    res_local = hi_x - lo_x
    boxsize_local = res_local * DX
    global_offset = onp.array([(lo_x - OFFSET) * DX, (lo_y - OFFSET) * DX, (lo_z - OFFSET) * DX])

    t_ic0 = time.time()
    q_grid, gp_grid, gm_grid = build_and_cache_super_box_ic()
    q_local_np, gp_local_np, gm_local_np = extract_cube_general_numpy(
        q_grid, gp_grid, gm_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, RES_SUPER, DX)
    q_local = jnp.asarray(q_local_np, dtype=jnp.float64)
    gp_local = jnp.asarray(gp_local_np, dtype=jnp.float64)
    gm_local = jnp.asarray(gm_local_np, dtype=jnp.float64)
    n_part_local = q_local.shape[0]

    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float64)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float64)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float64)
    n_part_full = q_full_flat.shape[0]
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}")

    t_dynsetup0 = time.time()
    cosmo = cheap_cosmo()
    schedule = driver.bullfrog_schedule(cosmo, A_INI, a_end, n_p, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, gp_local, gm_local, A_INI)
    x, pi = x.astype(jnp.float64), pi.astype(jnp.float64)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float64)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(jnp.float64)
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

    a_history = [A_INI]
    pos_history = [onp.asarray(x)]  # CPU, matching production's own memory profile -- see
                                    # module docstring (2): keeping these GPU-resident OOM'd
    t1 = time.time()
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_mid = x + ddrift1_n * pi
        mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float64)
        delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                               dtype_num=64, worder=2)

        phi_2lpt_full = _compute_ghost_phi(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                          n_part_full, RES_SUPER, BOXSIZE_SUPER, CHUNK_SIZE_FULL)
        ghosts = {
            "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
            "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
            "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
            "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
            "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
            "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
        }

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        delta_res_frozen = delta_actual - jnp.mean(delta_actual)

        def substep_body(carry, _):
            phi_c, phi_prev_c = carry
            lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
            num = (2.0 * phi_c - (1.0 - 0.5 * TAU * deta_n_val) * phi_prev_c
                  + CS ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
            phi_next = num / (1.0 + 0.5 * TAU * deta_n_val)
            return (phi_next, phi_c), None

        extra = warmstart_step0 if n == 0 else warmstart_per_step
        if extra > 0:
            (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)

        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

        x1, pi1 = _gather_kick_drift(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                     n_part_local, boxsize_local)

        if in_shell is not None:
            a_new = float(schedule["all_a"][n + 1])
            D_new = float(schedule["all_D"][n + 1])
            E_new = forcesplit.growth_E(cosmo, a_new)
            dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                       / cosmo.Dplusda(a_new))
            x_2lpt_local_new = q_local + forcesplit.psi_2lpt(D_new, E_new, gp_local, gm_local)
            pi_2lpt_local_new = gp_local + dEdD_new * gm_local
            x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
            pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

        x, pi = x1, pi1
        a_history.append(float(schedule["all_a"][n + 1]))
        pos_history.append(onp.asarray(x))

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s (N_P={n_p}), final a={a_history[-1]}")

    t_sel0 = time.time()
    a_arr = jnp.asarray(a_history, dtype=jnp.float64)
    pos_arr = jnp.asarray(onp.stack(pos_history, axis=0))

    def comoving_dist_jax(z):
        return jnp.asarray(comoving_dist(onp.asarray(z)))

    sel = select_lightcone_shell_jax(a_arr, pos_arr, comoving_dist_jax, observer_pos=jnp.zeros(3),
                                     global_offset=jnp.asarray(global_offset))
    pos_global = onp.asarray(sel["pos_global"])
    z_cross = onp.asarray(sel["z_cross"])
    crossed = onp.asarray(sel["crossed"])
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
    print(f"    ... saved to {out_path}, t_excl_ic={t_dyn+t_sel:.1f}s")
    return out_path


if __name__ == "__main__":
    import sys
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    run_chunk_fast(ix, iy, force=True)
    print("DONE")
