"""Fused-jit variant of lightcone_run_chunk_512_fp32.py's per-step body -- a memory-capacity
experiment, NOT an edit to that file (which is being concurrently modified for a different,
independent lever this session -- ghost-mesh resolution decoupling). See RESULTS.md's
"RES_SUB_CORE=512 with production BCs" section for the baseline this file is trying to beat:
at buffer_mpc=100 (inflow BC on), the UNFUSED per-step pipeline (separate eager scatter() for
delta_actual, then a separately-jitted `_compute_ghost_phi_fp32`, then an eager `jax.lax.scan`
substep loop, then a separately-jitted `_gather_kick_drift_fp32`, then a separately-jitted
`_apply_inflow_bc_fp32`) OOMs reproducibly by 5.17GiB, at the very first `scatter()` call, inside
DISCO-DJ's own unchunked `comoving_to_grid_space` position-conversion preprocessing step.

Hypothesis under test: `delta_actual`'s scatter() and the 3 gather() calls inside gather-kick-drift
all convert the EXACT SAME `x_mid` positions array to grid-space independently, once per top-level
JAX call, because each call is currently its own separate XLA executable across an eager Python
`for` loop -- XLA cannot CSE a temporary across separately-compiled executables. Fusing the ENTIRE
per-step body (scatter + ghost computation + substep scan + gather-kick-drift + inflow BC) into
ONE `jax.jit` function should let XLA's own CSE/buffer-assignment pass share that temporary (and
more aggressively reuse buffers generally across the whole step's graph) -- a real, but UNTESTED
until this file, lever. See NOTES_fused_jit_attempt.md for the actual result.

Deliberately does NOT import `_compute_ghost_phi_fp32` / `_gather_kick_drift_fp32` /
`_apply_inflow_bc_fp32` from `lightcone_run_chunk_512_fp32.py` -- that module is being edited
concurrently this session; importing from it would create a fragile dependency on its in-progress
state. Instead, the small pieces this file needs are duplicated here (same formulas, verified
against the original module's own docstring/logic by direct reading) so this file is fully
self-contained and independent.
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
BOXSIZE_SUPER = RES_SUPER * DX
K_F_SUPER = 2 * onp.pi / BOXSIZE_SUPER_PHYSICAL
TAU = hyperbolic.critical_damping(CS, K_F_SUPER)
CHUNK_SIZE_FULL = (RES_SUPER ** 3) // 64

WARMSTART_PER_STEP_FAST = 0
WARMSTART_STEP0_FAST = 1000


def chunk_size_for(res_local):
    # same convention as lightcone_run_chunk_512_fp32.py's own chunk_size_for: the smallest safe
    # divisor of res_local**3, to minimize chunked-op scratch at this memory-tight resolution.
    return res_local


# ---------------------------------------------------------------------------
# THE FUSED STEP: scatter(delta_actual) + ghost-phi computation + substep scan +
# gather-kick-drift + inflow BC, all inside ONE jax.jit graph.
# ---------------------------------------------------------------------------
_FUSED_STATIC_ARGNAMES = (
    "res_local", "n_part_local", "boxsize_local", "chunk_size_local",
    "n_part_full", "res_super", "boxsize_super", "chunk_size_full",
    "m_n_val", "extra", "apply_inflow",
)


def _fused_step_impl(
    x, pi, phi, phi_prev,
    q_local, gp_local, gm_local,
    q_full_flat, gp_full_flat, gm_full_flat,
    in_shell,
    idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi, idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi,
    D_mid, E_mid, D_new, E_new, dEdD_new,
    alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, tau, cs2,
    *,
    res_local, n_part_local, boxsize_local, chunk_size_local,
    n_part_full, res_super, boxsize_super, chunk_size_full,
    m_n_val, extra, apply_inflow,
):
    ddrift1_n_f32 = jnp.float32(ddrift1_n)
    x_mid = x + ddrift1_n_f32 * pi

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=jnp.float32)
    delta_actual = scatter(mesh0_local, x_mid, n_part_local, res_local, boxsize_local,
                           dtype_num=32, worder=2, chunk_size=chunk_size_local)

    # -- ghost potential (same formula as _compute_ghost_phi_fp32, inlined so it shares the SAME
    # XLA graph/buffer-assignment pass as everything else in this step) --
    x_2lpt_full = (q_full_flat + jnp.float32(D_mid) * gp_full_flat
                  + jnp.float32(E_mid) * gm_full_flat)
    mesh0_super = jnp.zeros((res_super,) * 3, dtype=jnp.float32)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                              dtype_num=32, worder=2, chunk_size=chunk_size_full)
    phi_2lpt_full = driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)

    ghosts = {
        "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
        "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
        "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
        "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
        "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
        "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
    }

    deta_n_val_f32 = jnp.float32(deta_n_val)
    tau_f32 = jnp.float32(tau)
    cs2_f32 = jnp.float32(cs2)
    delta_res_frozen = delta_actual - jnp.mean(delta_actual)

    def substep_body(carry, _):
        phi_c, phi_prev_c = carry
        lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
        num = (2.0 * phi_c - (1.0 - 0.5 * tau_f32 * deta_n_val_f32) * phi_prev_c
              + cs2_f32 * deta_n_val_f32 ** 2 * (lphi - delta_res_frozen))
        phi_next = num / (1.0 + 0.5 * tau_f32 * deta_n_val_f32)
        return (phi_next, phi_c), None

    if extra > 0:
        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
    (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

    alpha_n_f32 = jnp.float32(alpha_n)
    beta_n_f32 = jnp.float32(beta_n)
    ddrift2_n_f32 = jnp.float32(ddrift2_n)
    pi1 = alpha_n_f32 * pi
    for ax in range(3):
        acc_ax = -gradient(phi, DX, axis=ax)
        A_ax = gather(acc_ax, x_mid, n_part_tot=n_part_local, res=res_local, boxsize=boxsize_local,
                      dtype_num=32, worder=2, chunk_size=chunk_size_local)
        pi1 = pi1.at[:, ax].add(beta_n_f32 * A_ax)
    x1 = x_mid + ddrift2_n_f32 * pi1

    if apply_inflow:
        x_2lpt_local_new = (q_local + jnp.float32(D_new) * gp_local
                            + jnp.float32(E_new) * gm_local)
        pi_2lpt_local_new = gp_local + jnp.float32(dEdD_new) * gm_local
        x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
        pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

    return x1, pi1, phi, phi_prev


fused_step_fp32 = jax.jit(_fused_step_impl, static_argnames=_FUSED_STATIC_ARGNAMES)

# Variant with donate_argnums on (x, pi, phi, phi_prev) -- tried only if the plain version above
# doesn't close the memory gap (see NOTES_fused_jit_attempt.md). Safe to donate: after a step, the
# OLD x/pi/phi/phi_prev are never read again by the caller (run_chunk_512_fused reassigns
# x, pi = x1, pi1 and phi, phi_prev = the returned pair immediately, and the lightcone selector
# uses the NEW x, not the old one).
fused_step_fp32_donated = jax.jit(_fused_step_impl, static_argnames=_FUSED_STATIC_ARGNAMES,
                                  donate_argnums=(0, 1, 2, 3))


# ---------------------------------------------------------------------------
# UNFUSED REFERENCE (for correctness verification only): the same math, but as 3 SEPARATE
# jax.jit-compiled pieces + an eager scatter + an eager scan, mirroring
# lightcone_run_chunk_512_fp32.py's own structure exactly (duplicated here, not imported, to keep
# this file independent of that module's concurrent edits).
# ---------------------------------------------------------------------------
@functools.partial(jax.jit, static_argnums=(5, 6, 7, 8))
def _ref_compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                n_part_full, res_super, boxsize_super, chunk_size_full):
    x_2lpt_full = q_full_flat + jnp.float32(D_mid) * gp_full_flat + jnp.float32(E_mid) * gm_full_flat
    mesh0_super = jnp.zeros((res_super,) * 3, dtype=jnp.float32)
    delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                              dtype_num=32, worder=2, chunk_size=chunk_size_full)
    return driver.fft_poisson_solve(delta_2lpt_full, boxsize_super)


@jax.jit
def _ref_apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell, D_new, E_new, dEdD_new):
    x_2lpt_local_new = q_local + jnp.float32(D_new) * gp_local + jnp.float32(E_new) * gm_local
    pi_2lpt_local_new = gp_local + jnp.float32(dEdD_new) * gm_local
    x1_new = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
    pi1_new = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)
    return x1_new, pi1_new


@functools.partial(jax.jit, static_argnums=(6, 7, 8, 9))
def _ref_gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local, n_part_local,
                                boxsize_local, chunk_size_local):
    pi1 = jnp.float32(alpha_n) * pi
    for ax in range(3):
        acc_ax = -gradient(phi, DX, axis=ax)
        A_ax = gather(acc_ax, x_mid, n_part_tot=n_part_local, res=res_local, boxsize=boxsize_local,
                      dtype_num=32, worder=2, chunk_size=chunk_size_local)
        pi1 = pi1.at[:, ax].add(jnp.float32(beta_n) * A_ax)
    x1 = x_mid + jnp.float32(ddrift2_n) * pi1
    return x1, pi1


def unfused_step_reference(
    x, pi, phi, phi_prev,
    q_local, gp_local, gm_local,
    q_full_flat, gp_full_flat, gm_full_flat,
    in_shell,
    idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi, idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi,
    D_mid, E_mid, D_new, E_new, dEdD_new,
    alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, tau, cs2,
    res_local, n_part_local, boxsize_local, chunk_size_local,
    n_part_full, res_super, boxsize_super, chunk_size_full,
    m_n_val, extra, apply_inflow,
):
    """Eager per-step body, exactly matching lightcone_run_chunk_512_fp32.run_chunk_512_fp32's own
    per-BullFrog-step logic (separate top-level JAX calls across an eager Python driver) -- the
    thing the fused version above is being checked against."""
    shape_local = (res_local,) * 3
    x_mid = x + jnp.float32(ddrift1_n) * pi
    mesh0_local_ = jnp.zeros(shape_local, dtype=jnp.float32)
    delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                           dtype_num=32, worder=2, chunk_size=chunk_size_local)

    phi_2lpt_full = _ref_compute_ghost_phi_fp32(q_full_flat, gp_full_flat, gm_full_flat, D_mid, E_mid,
                                                n_part_full, res_super, boxsize_super, chunk_size_full)
    ghosts = {
        "x_lo": phi_2lpt_full[idx_x_lo][idx_y][:, idx_z],
        "x_hi": phi_2lpt_full[idx_x_hi][idx_y][:, idx_z],
        "y_lo": phi_2lpt_full[idx_x][:, idx_y_lo][:, idx_z],
        "y_hi": phi_2lpt_full[idx_x][:, idx_y_hi][:, idx_z],
        "z_lo": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_lo],
        "z_hi": phi_2lpt_full[idx_x][:, idx_y][:, :, idx_z_hi],
    }
    del phi_2lpt_full

    deta_n_val_f32 = jnp.float32(deta_n_val)
    tau_f32 = jnp.float32(tau)
    cs2_f32 = jnp.float32(cs2)
    delta_res_frozen = delta_actual - jnp.mean(delta_actual)
    del delta_actual

    def substep_body(carry, _):
        phi_c, phi_prev_c = carry
        lphi = apply_laplacian_open_xyz(phi_c, DX, ghosts)
        num = (2.0 * phi_c - (1.0 - 0.5 * tau_f32 * deta_n_val_f32) * phi_prev_c
              + cs2_f32 * deta_n_val_f32 ** 2 * (lphi - delta_res_frozen))
        phi_next = num / (1.0 + 0.5 * tau_f32 * deta_n_val_f32)
        return (phi_next, phi_c), None

    if extra > 0:
        (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=extra)
    (phi, phi_prev), _ = jax.lax.scan(substep_body, (phi, phi_prev), None, length=m_n_val)

    x1, pi1 = _ref_gather_kick_drift_fp32(phi, x_mid, pi, alpha_n, beta_n, ddrift2_n, res_local,
                                          n_part_local, boxsize_local, chunk_size_local)

    if apply_inflow:
        x1, pi1 = _ref_apply_inflow_bc_fp32(x1, pi1, q_local, gp_local, gm_local, in_shell,
                                            D_new, E_new, dEdD_new)

    return x1, pi1, phi, phi_prev


# ---------------------------------------------------------------------------
# Full driver, mirroring run_chunk_512_fp32 but calling the fused step once per BullFrog step.
# ---------------------------------------------------------------------------
def run_chunk_512_fused(ix, iy, buffer_mpc=100.0, n_p=N_P, iz=0,
                        shell_width=SHELL_WIDTH_DEFAULT, force=False,
                        warmstart_step0=WARMSTART_STEP0_FAST,
                        warmstart_per_step=WARMSTART_PER_STEP_FAST, out_tag="res512_fused",
                        use_donate=False):
    out_path = CACHE_DIR / f"chunk_{ix}_{iy}_lightcone_{out_tag}.npz"
    if out_path.exists() and not force:
        print(f"chunk ({ix},{iy}) [{out_tag}]: already cached at {out_path}")
        return out_path

    step_fn = fused_step_fp32_donated if use_donate else fused_step_fp32

    t0 = time.time()
    geo = build_lightcone_geometry()
    comoving_dist, r_to_z = geo["comoving_dist"], geo["r_to_z"]

    core_offset = onp.array([ix * BOXSIZE_CHUNK, iy * BOXSIZE_CHUNK, iz * BOXSIZE_CHUNK])
    r_min = float(onp.linalg.norm(core_offset))
    r_max = float(onp.linalg.norm(core_offset + BOXSIZE_CHUNK))
    z_near = float(r_to_z(r_min))
    a_end = min(1.0, 1.0 / (1.0 + z_near))
    print(f"=== chunk ({ix},{iy}) [FUSED, b={buffer_mpc} Mpc/h]: a_end={a_end:.6f}, "
         f"RES_SUB_CORE={RES_SUB_CORE}, TAU={TAU:.6e} ===", flush=True)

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

    q_full_flat = jnp.asarray(q_grid.reshape(-1, 3), dtype=jnp.float32)
    gp_full_flat = jnp.asarray(gp_grid.reshape(-1, 3), dtype=jnp.float32)
    gm_full_flat = jnp.asarray(gm_grid.reshape(-1, 3), dtype=jnp.float32)
    n_part_full = q_full_flat.shape[0]
    t_ic = time.time() - t_ic0
    print(f"    ... IC build/load+extraction {t_ic:.1f}s, n_part_local={n_part_local}, "
         f"n_part_full={n_part_full}", flush=True)
    chunk_size_local = chunk_size_for(res_local)

    del q_grid, gp_grid, gm_grid, q_local_np, gp_local_np, gm_local_np
    gc.collect()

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

    apply_inflow = shell_width > 0
    if apply_inflow:
        shell_lo = shell_width * DX
        shell_hi = (res_local - shell_width) * DX
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = jnp.zeros((n_part_local,), dtype=bool)  # unused dummy, keeps pytree shape fixed

    idx_x = wrap_idx_np(lo_x, hi_x, RES_SUPER)
    idx_y = wrap_idx_np(lo_y, hi_y, RES_SUPER)
    idx_z = wrap_idx_np(lo_z, hi_z, RES_SUPER)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RES_SUPER), int(hi_x % RES_SUPER)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RES_SUPER), int(hi_y % RES_SUPER)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RES_SUPER), int(hi_z % RES_SUPER)

    d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
    deta_max = float(hyperbolic.max_stable_deta(DX, CS, safety=0.9))

    global_offset_np = onp.asarray(global_offset, dtype=onp.float64)
    sel_state = IncrementalLightconeSelector(A_INI, onp.asarray(x) + global_offset_np,
                                             comoving_dist, observer_pos=onp.zeros(3))
    t1 = time.time()
    compile_events = []
    for n in range(n_p):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        d_eta = float(d_etas[n])
        m_n_val = max(4, int(round(d_eta / deta_max)))
        deta_n_val = d_eta / m_n_val
        extra = warmstart_step0 if n == 0 else warmstart_per_step

        a_new = float(schedule["all_a"][n + 1])
        D_new = float(schedule["all_D"][n + 1])
        E_new = forcesplit.growth_E(cosmo, a_new)
        dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda") / cosmo.Dplusda(a_new))

        t_step0 = time.time()
        x1, pi1, phi, phi_prev = step_fn(
            x, pi, phi, phi_prev,
            q_local, gp_local, gm_local,
            q_full_flat, gp_full_flat, gm_full_flat,
            in_shell,
            idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi, idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi,
            D_mid, E_mid, D_new, E_new, dEdD_new,
            alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val, TAU, CS ** 2,
            res_local=res_local, n_part_local=n_part_local, boxsize_local=boxsize_local,
            chunk_size_local=chunk_size_local,
            n_part_full=n_part_full, res_super=RES_SUPER, boxsize_super=BOXSIZE_SUPER,
            chunk_size_full=CHUNK_SIZE_FULL,
            m_n_val=m_n_val, extra=extra, apply_inflow=apply_inflow,
        )
        jax.block_until_ready((x1, pi1, phi, phi_prev))
        t_step = time.time() - t_step0
        compile_events.append((n, m_n_val, extra, t_step))

        x, pi = x1, pi1
        sel_state.update(a_new, onp.asarray(x) + global_offset_np)
        print(f"    ... step {n+1}/{n_p} done, m_n={m_n_val}, extra={extra}, a={a_new:.4f}, "
             f"step_time={t_step:.2f}s, elapsed={time.time()-t1:.1f}s", flush=True)

    t_dyn = time.time() - t1
    print(f"    ... dynamics {t_dyn:.1f}s (N_P={n_p}), final a={sel_state.prev_a}", flush=True)

    t_sel0 = time.time()
    sel = sel_state.finalize()
    pos_global = sel["pos_global"]
    crossed = sel["crossed"]
    t_sel = time.time() - t_sel0
    print(f"    ... selection {t_sel:.1f}s", flush=True)

    onp.savez_compressed(
        out_path, pos_full=pos_global.astype(onp.float32), crossed_full=crossed,
        global_offset=global_offset, boxsize_local=boxsize_local,
        ix=ix, iy=iy, iz=iz, buffer_mpc=buffer_mpc, buf_cells=buf_cells, res_local=res_local,
        r_min=r_min, r_max=r_max, z_near=z_near, a_end=a_end,
        n_p=n_p, wall_time_s=time.time() - t0,
        t_ic=t_ic, t_dyn=t_dyn, t_sel=t_sel, t_excl_ic=t_dyn + t_sel,
        step_times=onp.array([e[3] for e in compile_events]),
        step_m_n=onp.array([e[1] for e in compile_events]),
    )
    print(f"    ... saved to {out_path}, t_excl_ic={t_dyn+t_sel:.1f}s, wall_total={time.time()-t0:.1f}s",
         flush=True)
    return out_path


# ---------------------------------------------------------------------------
# Correctness verification at small/cheap scale: fused_step_fp32 vs unfused_step_reference on
# identical synthetic random inputs. Run with: python3 lightcone_run_chunk_512_fused.py verify
# ---------------------------------------------------------------------------
def verify_fused_step_correctness(apply_inflow=True, seed=0):
    rng = onp.random.default_rng(seed)

    res_local = 16
    res_super = 32
    n_part_local = res_local ** 3
    n_part_full = res_super ** 3
    boxsize_local = res_local * DX
    boxsize_super = res_super * DX
    chunk_size_local = res_local          # divides res_local**3 exactly
    chunk_size_full = res_super ** 2      # divides res_super**3 exactly

    lo_x = 5
    idx_x = jnp.asarray(onp.arange(lo_x, lo_x + res_local) % res_super)
    idx_y = jnp.asarray(onp.arange(lo_x + 1, lo_x + 1 + res_local) % res_super)
    idx_z = jnp.asarray(onp.arange(lo_x + 2, lo_x + 2 + res_local) % res_super)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % res_super), int((lo_x + res_local) % res_super)
    idx_y_lo, idx_y_hi = int((lo_x) % res_super), int((lo_x + 1 + res_local) % res_super)
    idx_z_lo, idx_z_hi = int((lo_x + 1) % res_super), int((lo_x + 2 + res_local) % res_super)

    def rand_pos(n, boxsize):
        return jnp.asarray(rng.uniform(0, boxsize, size=(n, 3)), dtype=jnp.float32)

    x = rand_pos(n_part_local, boxsize_local)
    pi = jnp.asarray(rng.normal(scale=0.01, size=(n_part_local, 3)), dtype=jnp.float32)
    phi = jnp.asarray(rng.normal(scale=0.1, size=(res_local,) * 3), dtype=jnp.float32)
    phi_prev = jnp.asarray(rng.normal(scale=0.1, size=(res_local,) * 3), dtype=jnp.float32)

    q_local = rand_pos(n_part_local, boxsize_local)
    gp_local = jnp.asarray(rng.normal(scale=1.0, size=(n_part_local, 3)), dtype=jnp.float32)
    gm_local = jnp.asarray(rng.normal(scale=1.0, size=(n_part_local, 3)), dtype=jnp.float32)

    q_full_flat = rand_pos(n_part_full, boxsize_super)
    gp_full_flat = jnp.asarray(rng.normal(scale=1.0, size=(n_part_full, 3)), dtype=jnp.float32)
    gm_full_flat = jnp.asarray(rng.normal(scale=1.0, size=(n_part_full, 3)), dtype=jnp.float32)

    shell_lo, shell_hi = 1 * DX, (res_local - 1) * DX
    in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)

    D_mid, E_mid = 0.62, 0.015
    D_new, E_new, dEdD_new = 0.64, 0.016, 1.02
    alpha_n, beta_n, ddrift1_n, ddrift2_n = 1.0, 0.05, 0.5, 0.5
    deta_n_val = 0.02
    tau, cs2 = float(TAU), float(CS ** 2)
    m_n_val, extra = 5, 3

    common_args = dict(
        res_local=res_local, n_part_local=n_part_local, boxsize_local=boxsize_local,
        chunk_size_local=chunk_size_local, n_part_full=n_part_full, res_super=res_super,
        boxsize_super=boxsize_super, chunk_size_full=chunk_size_full,
        m_n_val=m_n_val, extra=extra, apply_inflow=apply_inflow,
    )
    args = (
        x, pi, phi, phi_prev, q_local, gp_local, gm_local, q_full_flat, gp_full_flat, gm_full_flat,
        in_shell, idx_x, idx_y, idx_z, idx_x_lo, idx_x_hi, idx_y_lo, idx_y_hi, idx_z_lo, idx_z_hi,
        D_mid, E_mid, D_new, E_new, dEdD_new, alpha_n, beta_n, ddrift1_n, ddrift2_n, deta_n_val,
        tau, cs2,
    )

    x1_ref, pi1_ref, phi_ref, phi_prev_ref = unfused_step_reference(*args, **common_args)
    x1_fused, pi1_fused, phi_fused, phi_prev_fused = fused_step_fp32(*args, **common_args)

    def relerr(a, b, name):
        a, b = onp.asarray(a), onp.asarray(b)
        absdiff = onp.max(onp.abs(a - b))
        denom = onp.maximum(onp.max(onp.abs(a)), 1e-12)
        rel = absdiff / denom
        print(f"    {name}: max|diff|={absdiff:.3e}, max|ref|={denom:.3e}, rel={rel:.3e}")
        return rel

    print(f"  apply_inflow={apply_inflow}:")
    r1 = relerr(x1_ref, x1_fused, "x1")
    r2 = relerr(pi1_ref, pi1_fused, "pi1")
    r3 = relerr(phi_ref, phi_fused, "phi")
    r4 = relerr(phi_prev_ref, phi_prev_fused, "phi_prev")
    worst = max(r1, r2, r3, r4)
    ok = worst < 1e-4
    print(f"  worst relative error = {worst:.3e}  ->  {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "verify":
        print("=== verifying fused_step_fp32 vs unfused_step_reference (small synthetic scale) ===",
             flush=True)
        ok1 = verify_fused_step_correctness(apply_inflow=True)
        ok2 = verify_fused_step_correctness(apply_inflow=False)
        print(f"\nOVERALL: {'PASS' if (ok1 and ok2) else 'FAIL'}", flush=True)
        sys.exit(0 if (ok1 and ok2) else 1)
    else:
        ix, iy = int(sys.argv[1]), int(sys.argv[2])
        buffer_mpc = float(sys.argv[3]) if len(sys.argv) > 3 else 100.0
        out_tag = sys.argv[4] if len(sys.argv) > 4 else f"res512_fused_b{int(buffer_mpc)}"
        run_chunk_512_fused(ix, iy, buffer_mpc=buffer_mpc, force=True, out_tag=out_tag)
        print("DONE")
