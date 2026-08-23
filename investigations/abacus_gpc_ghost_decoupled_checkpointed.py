"""Infrastructure development, per direct user instruction, run IN PARALLEL with the main 2 Gpc/h
max-resolution chunked-assembly job: the checkpointing/chunking machinery needed to do actual
GRADIENT-based field-level inference at this scale, using "our production model" (the open-
boundary/buffer/2LPT-ghost architecture, `hyppm.driver`/`hyperbolic`/`forcesplit` primitives --
NOT `sampler_premise_forward`, which is a separate, small-scale-only reimplementation used only in
the Abacus bias-inference track).

This project ALREADY solved the core version of this problem once before
(`checkpointed_multi_chunk.py`'s own `jax.checkpoint`-per-BullFrog-step pattern, "Task 4" in an
earlier session) -- but that wrapping was built for the SAME-resolution ghost/core case, and the
NEW ghost-mesh-decoupled core built for today's own 2 Gpc/h assembly
(`abacus_gpc_ghost_decoupled_core.py`) is a plain, uncheckpointed Python loop. This file ports the
SAME checkpointing pattern onto that new core, verifies it forward-pass-matches the uncheckpointed
version exactly, and then tests actual `jax.grad`-ability and its own memory cost directly (not
assumed) at increasing resolution, to find where the NEXT real memory wall sits for gradient-based
(not just forward) inference at this scale.
"""
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter, gather

from hyppm import driver, forcesplit, kernelsplit, hyperbolic
from hyppm.operators import gradient, apply_laplacian
from buffer_width_test import apply_laplacian_open_xyz
from abacus_gpc_ghost_decoupled_core import (fine_range_to_coarse_idx, fine_single_to_coarse_idx,
                                             run_chunk_ghost_decoupled)
from abacus_openboundary_inflow_core import chunked_ghost_density


def run_chunk_ghost_decoupled_checkpointed(
    cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
    q_ghost_flat, gp_ghost_flat, gm_ghost_flat,
    res_local, boxsize_local, dx_local,
    res_ghost, boxsize_ghost, dx_ghost,
    lo_fine, hi_fine,
    a_ini, a_end, n_p, cs=1.0,
    shell_width=10, chunk_size_local=None, chunk_size_ghost=None, n_chunks_ghost=1,
    apply_correction=True, warm_start_predictor="growth_scaled",
    warmstart_step0=1000, warmstart_per_step=0,
    use_checkpoint=True,
):
    """Same computation as `run_chunk_ghost_decoupled`, but each BullFrog step is wrapped in
    `jax.checkpoint` (matching `checkpointed_multi_chunk.py`'s own established pattern) so that
    reverse-mode AD does not need to hold all `n_p` steps' own full-resolution residuals live
    simultaneously -- the SAME fix this project already validated once for the same-resolution
    open-boundary core, ported here for the ghost-mesh-decoupled one. `use_checkpoint=False`
    reproduces the plain (uncheckpointed) forward pass exactly, for regression verification."""
    ghost_factor = int(round(dx_ghost / dx_local))
    assert abs(ghost_factor * dx_local - dx_ghost) < 1e-6

    k_f_ghost = 2 * onp.pi / boxsize_ghost
    tau = float(hyperbolic.critical_damping(cs, k_f_ghost))

    if apply_correction:
        c0, c1, c2 = kernelsplit.refit_composite_ratio(res_local, boxsize_local)
        c0, c1, c2 = float(c0), float(c1), float(c2)
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    dtype = jnp.float64
    n_part_local = q_local.shape[0]
    n_part_ghost_full = q_ghost_flat.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, a_ini, a_end, n_p, dtype_num=64)
    x0, pi0 = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, a_ini)
    x0, pi0 = x0.astype(dtype), pi0.astype(dtype)

    shape_local = (res_local,) * 3
    kernel_local = driver.precompute_poisson_kernel(shape_local, boxsize_local, dtype_num=64)
    kernel_ghost = driver.precompute_poisson_kernel((res_ghost,) * 3, boxsize_ghost, dtype_num=64)
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x0, n_part_local, res_local, boxsize_local, dtype_num=64,
                     worder=2, chunk_size=chunk_size_local)
    phi0 = driver.fft_poisson_solve_precomputed(delta0, kernel_local).astype(dtype)
    phi_prev0 = phi0

    idx_x = fine_range_to_coarse_idx(lo_fine, hi_fine, ghost_factor, res_ghost)
    idx_y, idx_z = idx_x, idx_x
    idx_lo = fine_single_to_coarse_idx((lo_fine - 1) % (res_ghost * ghost_factor), ghost_factor,
                                       res_ghost)
    idx_hi = fine_single_to_coarse_idx(hi_fine % (res_ghost * ghost_factor), ghost_factor, res_ghost)

    if shell_width > 0:
        shell_lo = shell_width * dx_local
        shell_hi = (res_local - shell_width) * dx_local
        in_shell = jnp.any((q_local < shell_lo) | (q_local >= shell_hi), axis=-1)
    else:
        in_shell = None

    def make_step(n):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        d_etas = onp.asarray(driver.conformal_time_increments(cosmo, schedule["all_a"]))
        deta_max = float(hyperbolic.max_stable_deta(dx_local, cs, safety=0.9))
        m_n_val = max(int(onp.round(d_etas[n] / deta_max)), 4)
        deta_n_val = d_etas[n] / m_n_val
        extra = warmstart_step0 if n == 0 else warmstart_per_step

        def step(x, pi, phi, phi_prev, gp_flat, gm_flat):
            phi_l, phi_prev_l = phi, phi_prev
            if warm_start_predictor == "growth_scaled":
                a_n = float(schedule["all_a"][n + 1])
                a_prev = float(schedule["all_a"][n])
                gscale = forcesplit.growth_D(cosmo, a_n) / forcesplit.growth_D(cosmo, a_prev)
                phi_l = phi_l * gscale
                phi_prev_l = phi_prev_l * gscale
            elif warm_start_predictor is not None:
                raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

            x_mid = x + ddrift1_n * pi
            mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
            delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                                   dtype_num=64, worder=2, chunk_size=chunk_size_local)

            if n_chunks_ghost > 1:
                # Nested jax.checkpoint: see chunked_core.py's identical fix for the full
                # rationale -- this closes a backward-only 1.42GiB OOM at res_ghost=576 that
                # persisted at n_chunks_ghost in {32,64} identically (more chunks did not help).
                def _ghost_density_fn(q_, gp_, gm_, D_, E_):
                    return chunked_ghost_density(q_, gp_, gm_, D_, E_, res_ghost, boxsize_ghost,
                                                 n_chunks_ghost, dtype=dtype,
                                                 chunk_size=chunk_size_ghost)
                delta_2lpt_ghost = jax.checkpoint(_ghost_density_fn)(q_ghost_flat, gp_flat,
                                                                     gm_flat, D_mid, E_mid)
            else:
                x_2lpt_ghost_full = q_ghost_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_flat, gm_flat)
                mesh0_ghost = jnp.zeros((res_ghost,) * 3, dtype=dtype)
                delta_2lpt_ghost = scatter(mesh0_ghost, x_2lpt_ghost_full, n_part_ghost_full,
                                          res_ghost, boxsize_ghost, dtype_num=64, worder=2,
                                          chunk_size=chunk_size_ghost)
            phi_for_ghosts = driver.fft_poisson_solve_precomputed(delta_2lpt_ghost, kernel_ghost)
            ghosts = {
                "x_lo": phi_for_ghosts[idx_lo][idx_y][:, idx_z],
                "x_hi": phi_for_ghosts[idx_hi][idx_y][:, idx_z],
                "y_lo": phi_for_ghosts[idx_x][:, idx_lo][:, idx_z],
                "y_hi": phi_for_ghosts[idx_x][:, idx_hi][:, idx_z],
                "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_lo],
                "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_hi],
            }

            delta_res_frozen = delta_actual - jnp.mean(delta_actual)

            def substep_body(carry, _):
                phi_c, phi_prev_c = carry
                lphi = apply_laplacian_open_xyz(phi_c, dx_local, ghosts)
                num = (2.0 * phi_c - (1.0 - 0.5 * tau * deta_n_val) * phi_prev_c
                      + cs ** 2 * deta_n_val ** 2 * (lphi - delta_res_frozen))
                phi_next = num / (1.0 + 0.5 * tau * deta_n_val)
                return (phi_next, phi_c), None

            phi_ws, phi_prev_ws = phi_l, phi_prev_l
            if extra > 0:
                (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi_l, phi_prev_l), None,
                                                        length=extra)
            (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi_ws, phi_prev_ws), None,
                                                  length=m_n_val)

            if apply_correction:
                Ls = apply_laplacian(delta_res_frozen, dx_local)
                phi_corrected = c0 * phi_c + c1 * delta_res_frozen + c2 * Ls
            else:
                phi_corrected = phi_c
            acc_grid = [-gradient(phi_corrected, dx_local, axis=ax) for ax in range(3)]
            A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                      boxsize=boxsize_local, dtype_num=64, worder=2,
                                      chunk_size=chunk_size_local)
                              for ax in range(3)], axis=-1)

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1

            if in_shell is not None:
                D_new = schedule["all_D"][n + 1]
                a_new = schedule["all_a"][n + 1]
                E_new = forcesplit.growth_E(cosmo, a_new)
                dEdD_new = (cosmo.get_interpolated_property(a_new, "a", "D2plusda")
                           / cosmo.Dplusda(a_new))
                x_2lpt_local_new = (q_local
                                   + forcesplit.psi_2lpt(D_new, E_new, grad_phi_ini_local,
                                                         grad_inv_mu2_local))
                pi_2lpt_local_new = grad_phi_ini_local + dEdD_new * grad_inv_mu2_local
                x1 = jnp.where(in_shell[:, None], x_2lpt_local_new, x1)
                pi1 = jnp.where(in_shell[:, None], pi_2lpt_local_new, pi1)

            return x1, pi1, phi_c, phi_prev_c
        return jax.checkpoint(step) if use_checkpoint else step

    x, pi, phi, phi_prev = x0, pi0, phi0, phi_prev0
    for n in range(n_p):
        step_fn = make_step(n)
        x, pi, phi, phi_prev = step_fn(x, pi, phi, phi_prev, gp_ghost_flat, gm_ghost_flat)

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local


if __name__ == "__main__":
    import sys
    from discodj import DiscoDJ
    from abacus_ic_recovery_test import patch_abacus_cosmology, ABACUS_COSMO_KWARGS

    RES_TEST = int(sys.argv[1]) if len(sys.argv) > 1 else 144
    BUF_TEST = 30
    RES_LOCAL_TEST = RES_TEST + 2 * BUF_TEST
    BOXSIZE_TOTAL = 2000.0
    RES_GHOST_TEST = int(sys.argv[2]) if len(sys.argv) > 2 else 144
    DX_GHOST_TEST = BOXSIZE_TOTAL / RES_GHOST_TEST
    _ghost_factor_test = int(sys.argv[3]) if len(sys.argv) > 3 else 8
    DX_LOCAL_TEST = DX_GHOST_TEST / _ghost_factor_test
    BOXSIZE_CORE_TEST = RES_TEST * DX_LOCAL_TEST
    BOXSIZE_LOCAL_TEST = RES_LOCAL_TEST * DX_LOCAL_TEST

    print(f"=== Checkpointed ghost-decoupled core: forward regression + gradient feasibility, "
         f"RES_TEST={RES_TEST} (RES_LOCAL={RES_LOCAL_TEST}) ===", flush=True)
    t0 = time.time()
    patch_abacus_cosmology()
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
                     precision="double").with_timetables().cosmo)

    key = jax.random.PRNGKey(0)
    k1, k2 = jax.random.split(key)
    q_local = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_LOCAL_TEST, boxsize=BOXSIZE_LOCAL_TEST, cosmo=ABACUS_COSMO_KWARGS,
               precision="double").q).reshape(-1, 3), dtype=jnp.float64)
    gp_local = jax.random.normal(k1, q_local.shape, dtype=jnp.float64) * 0.05
    gm_local = jnp.zeros_like(gp_local)

    q_ghost = jnp.asarray(onp.asarray(
        DiscoDJ(dim=3, res=RES_GHOST_TEST, boxsize=BOXSIZE_TOTAL, cosmo=ABACUS_COSMO_KWARGS,
               precision="double").q).reshape(-1, 3), dtype=jnp.float64)
    gp_ghost = jax.random.normal(k2, q_ghost.shape, dtype=jnp.float64) * 0.05
    gm_ghost = jnp.zeros_like(gp_ghost)

    import os
    chunk_size_local = int(os.environ.get("CHUNK_SIZE_LOCAL", "0")) or None
    chunk_size_ghost = int(os.environ.get("CHUNK_SIZE_GHOST", "0")) or None
    n_chunks_ghost = int(os.environ.get("N_CHUNKS_GHOST", "1"))
    common = dict(res_local=RES_LOCAL_TEST, boxsize_local=BOXSIZE_LOCAL_TEST, dx_local=DX_LOCAL_TEST,
                 res_ghost=RES_GHOST_TEST, boxsize_ghost=BOXSIZE_TOTAL, dx_ghost=DX_GHOST_TEST,
                 lo_fine=-BUF_TEST, hi_fine=RES_TEST + BUF_TEST,
                 a_ini=1.0 / 100.0, a_end=1.0 / 1.2, n_p=6, cs=1.0, shell_width=10,
                 chunk_size_local=chunk_size_local, chunk_size_ghost=chunk_size_ghost,
                 n_chunks_ghost=n_chunks_ghost,
                 apply_correction=True, warm_start_predictor="growth_scaled",
                 warmstart_step0=1000, warmstart_per_step=0)
    print(f"chunk_size_local={chunk_size_local}  chunk_size_ghost={chunk_size_ghost}  "
         f"n_chunks_ghost={n_chunks_ghost}", flush=True)

    print("--- forward regression: checkpointed vs uncheckpointed ---", flush=True)
    t1 = time.time()
    pos_ref, _, _, _ = run_chunk_ghost_decoupled(cosmo, q_local, gp_local, gm_local, q_ghost,
                                                 gp_ghost, gm_ghost, **common)
    print(f"uncheckpointed forward: {time.time()-t1:.1f}s", flush=True)
    t1 = time.time()
    pos_ck, _, _, _ = run_chunk_ghost_decoupled_checkpointed(cosmo, q_local, gp_local, gm_local,
                                                             q_ghost, gp_ghost, gm_ghost,
                                                             use_checkpoint=True, **common)
    print(f"checkpointed forward: {time.time()-t1:.1f}s", flush=True)
    rel = float(jnp.linalg.norm(pos_ck - pos_ref) / jnp.linalg.norm(pos_ref))
    print(f"rel diff (checkpointed vs uncheckpointed): {rel:.3e}", flush=True)
    assert rel < 1e-10, "checkpointed core does NOT match the uncheckpointed reference!"
    print("PASS: checkpointed forward pass matches exactly.", flush=True)

    print("\n--- gradient feasibility test ---", flush=True)
    def loss(gp_local_):
        x_final, n_part, _, _ = run_chunk_ghost_decoupled_checkpointed(
            cosmo, q_local, gp_local_, gm_local, q_ghost, gp_ghost, gm_ghost, **common)
        return 0.5 * jnp.sum(x_final ** 2)

    t1 = time.time()
    g = jax.grad(loss)(gp_local)
    g.block_until_ready()
    print(f"jax.grad(loss)(gp_local) succeeded: {time.time()-t1:.1f}s  "
         f"grad norm={float(jnp.linalg.norm(g)):.4e}", flush=True)

    print(f"\ntotal wall time: {time.time()-t0:.1f}s", flush=True)
    print("DONE", flush=True)
