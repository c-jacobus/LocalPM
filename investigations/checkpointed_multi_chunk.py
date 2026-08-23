"""jax.checkpoint version of multi_chunk_tiling.run_open_buffered_subbox_general, same memory-
management fix as checkpointed_buffered_subbox.py (RESULTS.md, twenty-first session, multi-chunk
gradient assembly test) -- needed because the non-checkpointed version's reverse-mode AD would
otherwise retain all N_P=6 BullFrog steps' full-resolution residuals simultaneously, OOMing on any
practically-available GPU (a 32GB V100 needed ~25GB even for a SINGLE chunk's checkpointed
gradient; 8 chunks' worth of un-checkpointed backward passes would be far worse)."""
import jax
import jax.numpy as jnp

import buffer_width_test as bwt
from hyppm import driver, forcesplit, kernelsplit
from hyppm.operators import gradient, apply_laplacian
from discodj.core.scatter_and_gather import scatter, gather

from multi_chunk_tiling import extract_cube_general, wrap_idx
import monolithic_phi_history
import build_2lpt_ghost_history


def _tidal_tensor_from_phi(phi_full, dx, idx_x, idx_y, idx_z, r_smooth):
    """Second-derivative (tidal) tensor of the LARGE-SCALE-ONLY component of `phi_full` (Gaussian-
    smoothed at scale `r_smooth` in Fourier space -- equivalent to smoothing the source density
    before re-solving Poisson, since both operations are linear and translation-invariant, but
    cheaper: reuses the phi already built for the ghosts instead of a second Poisson solve),
    evaluated at the chunk's own geometric center via central finite differences on the SAME
    dx-spaced mesh. Smoothing is essential, not optional: WITHOUT it, `phi_full`'s own curvature at
    the chunk's center is dominated by the chunk's OWN nearby mass distribution -- exactly what the
    chunk's own interior dynamics already computes via its local Poisson solve -- and adding it
    again would double-count, not supply new (super-chunk-scale) information. `r_smooth` should be
    >= the chunk's own extent so only genuinely EXTERNAL (wavelength > chunk size) tidal content
    survives.

    `idx_x`/`idx_y`/`idx_z` are the LOCAL-to-GLOBAL index maps already built for the ghost lookups
    in `_run_open_buffered_subbox_core` (reused here, not recomputed) -- their own center entry is
    the GLOBAL grid index of the chunk's geometric center by construction (buffer is symmetric, so
    the buffered region's center coincides with the core region's center).
    """
    res_super = phi_full.shape[0]
    k1d = jnp.fft.fftfreq(res_super, d=dx) * 2.0 * jnp.pi
    kx, ky, kz = jnp.meshgrid(k1d, k1d, k1d, indexing="ij")
    k2 = kx ** 2 + ky ** 2 + kz ** 2
    window = jnp.exp(-0.5 * k2 * r_smooth ** 2)
    phi_smooth = jnp.real(jnp.fft.ifftn(jnp.fft.fftn(phi_full) * window))

    n_local = idx_x.shape[0]
    c = n_local // 2
    ix, iy, iz = idx_x[c], idx_y[c], idx_z[c]
    ix_m, ix_p = idx_x[(c - 1) % n_local], idx_x[(c + 1) % n_local]
    iy_m, iy_p = idx_y[(c - 1) % n_local], idx_y[(c + 1) % n_local]
    iz_m, iz_p = idx_z[(c - 1) % n_local], idx_z[(c + 1) % n_local]

    p = phi_smooth
    t_xx = (p[ix_p, iy, iz] - 2 * p[ix, iy, iz] + p[ix_m, iy, iz]) / dx ** 2
    t_yy = (p[ix, iy_p, iz] - 2 * p[ix, iy, iz] + p[ix, iy_m, iz]) / dx ** 2
    t_zz = (p[ix, iy, iz_p] - 2 * p[ix, iy, iz] + p[ix, iy, iz_m]) / dx ** 2
    t_xy = (p[ix_p, iy_p, iz] - p[ix_p, iy_m, iz] - p[ix_m, iy_p, iz] + p[ix_m, iy_m, iz]) / (4 * dx ** 2)
    t_xz = (p[ix_p, iy, iz_p] - p[ix_p, iy, iz_m] - p[ix_m, iy, iz_p] + p[ix_m, iy, iz_m]) / (4 * dx ** 2)
    t_yz = (p[ix, iy_p, iz_p] - p[ix, iy_p, iz_m] - p[ix, iy_m, iz_p] + p[ix, iy_m, iz_m]) / (4 * dx ** 2)
    return jnp.array([[t_xx, t_xy, t_xz],
                      [t_xy, t_yy, t_yz],
                      [t_xz, t_yz, t_zz]])


def run_open_buffered_subbox_general_checkpointed(cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
                                                   lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint=True,
                                                   chunk_size_local=None, chunk_size_full=None,
                                                   apply_zero_mode_projection=True,
                                                   m_substep_multiplier=1, m_extra_time_multiplier=1,
                                                   tidal_smoothing_scale=None, oracle_phi_tag=None,
                                                   precomputed_ghost_tag=None, warmstart_step0=0,
                                                   warmstart_per_step=0, apply_correction=False,
                                                   warm_start_predictor=None):
    """`chunk_size_local`/`chunk_size_full` (this session): threaded into every scatter/gather call
    below at the corresponding particle-count scale -- `chunk_size_local` for the chunk's own
    delta0/delta_actual/A_mid calls (n_part_local), `chunk_size_full` for the per-step
    full-superbox ghost scatter (`delta_2lpt_full`, 134M particles at res_super=512 -- the single
    most expensive, and previously UNCHUNKED, call in this function). TWO separate parameters, not
    one shared `chunk_size`, because n_part_local (e.g. 358^3 = 2^3*179^3 at res_super=512) and
    n_part_full (512^3 = 2^27) generally share no large common divisor, and DISCO-DJ's own
    chunk_size implementation requires each particle count to be evenly divisible by its own
    resulting n_chunks (discovered empirically this session). Same memory/latency batching knob as
    `run_no_split_chunked.py`, verified there to be a pure reordering of floating-point summation
    (~1e-15 relative), not a numerics change -- reverified here against the independent
    non-checkpointed `multi_chunk_tiling.run_open_buffered_subbox_general` in
    `verify_checkpointed_chunked_edit.py`. Also hoists `grad_phi_ini_grid`/`grad_inv_mu2_grid`'s
    flattening OUT of the per-BullFrog-step closure (previously re-reshaped, i.e. re-ALLOCATED at
    ~3.2GB apiece, on EVERY one of the 6 steps, even though the grid values never change across
    steps within one chunk) -- both fixes needed to fit the res_super=512 seed-variance
    continuation on this session's 40GB-A100-only node (no larger single-GPU option on this
    cluster); defaults of `None` preserve the exact prior behavior for every existing caller
    (128/256, which never needed this)."""
    q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
    res_local = hi_x - lo_x
    assert (hi_y - lo_y) == res_local and (hi_z - lo_z) == res_local, "chunks here are always cubic"

    q_full_flat = q_grid.reshape(-1, 3)
    gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
    gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)

    return _run_open_buffered_subbox_core(
        cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, q_full_flat, gp_full_flat, gm_full_flat,
        res_local, bwt.RES_SUPER, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint,
        chunk_size_local, chunk_size_full, apply_zero_mode_projection, m_substep_multiplier,
        m_extra_time_multiplier, tidal_smoothing_scale, oracle_phi_tag, precomputed_ghost_tag,
        warmstart_step0, warmstart_per_step, apply_correction, warm_start_predictor)


def run_open_buffered_subbox_prextracted_checkpointed(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
                                                       q_full_flat, gp_full_flat, gm_full_flat,
                                                       res_local, res_super,
                                                       lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
                                                       use_checkpoint=True,
                                                       chunk_size_local=None, chunk_size_full=None,
                                                       apply_zero_mode_projection=True,
                                                       m_substep_multiplier=1, m_extra_time_multiplier=1,
                                                       tidal_smoothing_scale=None, oracle_phi_tag=None,
                                                       precomputed_ghost_tag=None, warmstart_step0=0,
                                                       warmstart_per_step=0, apply_correction=False,
                                                       warm_start_predictor=None):
    """Same computation as `run_open_buffered_subbox_general_checkpointed`, but takes
    PRE-EXTRACTED local kernels and PRE-FLATTENED full-box kernels directly, instead of grid-shaped
    q_grid/grad_phi_ini_grid/grad_inv_mu2_grid + doing extraction/reshaping internally. Needed
    because `extract_cube_general` requires grid-shaped input while the per-step full-superbox
    ghost scatter requires flat input -- previously both were built fresh from the SAME grid-shaped
    parameters inside one call, so both (~19GB combined at res_super=512) were simultaneously
    GPU-resident for the whole call, on top of everything else, still enough to OOM a 40GB A100
    even after chunking scatter/gather and hoisting the per-step reshape (this session's earlier
    fixes). Caller is responsible for extracting each chunk's own local kernels via
    `extract_cube_general` WHILE the grid-shaped originals are still resident, then freeing them and
    building q_full_flat/gp_full_flat/gm_full_flat ONCE (identical across all 8 chunks) -- see
    `multi_chunk_resolution_scan.run_config`'s `free_ic_during_chunks` branch for the intended
    calling pattern. Verified against the grid-shaped entry point (and, transitively, against the
    independent non-checkpointed sibling) in `verify_prextracted_checkpointed.py`.

    `apply_zero_mode_projection` (this session, investigating the res_super=512 low-k P(k)
    anomaly): if False, skips `delta_res -= mean(delta_res)` on this chunk's own OWN local
    `delta_actual` every substep. `hyperbolic._project_zero_mode`'s own docstring justifies this
    projection as removing "unphysical residual-CIC shot noise, ... since the true zero mode is
    fixed by the analytic 2LPT term" -- true for the OLD split architecture, where the source was
    a RESIDUAL after subtracting an analytic 2LPT baseline. Here `delta_actual` is the FULL local
    density of an OPEN (non-periodic) chunk, not a residual -- its local mean is a genuine
    large-scale signal (this chunk's own true over/underdensity), not shot noise, and forcibly
    zeroing it modifies the elliptic problem's SOURCE while its boundary (2LPT ghost) values stay
    correct (verified separately, `diagnose_2lpt_fundamental_mode.py`: bare 2LPT matches the true
    field to 1-r(k)~2e-6, P_ratio~0.998 at k_F) -- a mismatched source+boundary elliptic problem
    generically relaxes to a smoothly-wrong interior solution, not a simple missing constant (a
    per-chunk CONSTANT-offset model only explained ~6% of the actual residual power at k_F,
    `diagnose_block_bias_power.py`), consistent with the observed signature (coherent GAIN error,
    large residual/mono cross-term, not incoherent per-chunk noise). Default `True` preserves
    existing behavior exactly for every prior result (128/256, and this session's own 512 seed=0/1
    runs)."""
    return _run_open_buffered_subbox_core(
        cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, q_full_flat, gp_full_flat, gm_full_flat,
        res_local, res_super, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint,
        chunk_size_local, chunk_size_full, apply_zero_mode_projection, m_substep_multiplier,
        m_extra_time_multiplier, tidal_smoothing_scale, oracle_phi_tag, precomputed_ghost_tag,
        warmstart_step0, warmstart_per_step, apply_correction, warm_start_predictor)


def _run_open_buffered_subbox_core(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
                                   q_full_flat, gp_full_flat, gm_full_flat, res_local, RS,
                                   lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint,
                                   chunk_size_local, chunk_size_full, apply_zero_mode_projection=True,
                                   m_substep_multiplier=1, m_extra_time_multiplier=1,
                                   tidal_smoothing_scale=None, oracle_phi_tag=None,
                                   precomputed_ghost_tag=None, warmstart_step0=0, warmstart_per_step=0,
                                   apply_correction=False, warm_start_predictor=None):
    """Shared step logic for both entry points above -- factored out so the two callers (grid-
    shaped vs pre-extracted/pre-flattened) can never drift apart in their actual dynamics.

    `apply_correction`/`warm_start_predictor` (ported from `driver.run_no_split`'s own already-
    validated, RECOMMENDED-for-new-work levers -- found MISSING from this function while chasing
    the r(k) deficit in the phase-matched Abacus comparison; `driver.run_no_split` has carried both
    for a long time, but this open-boundary core never got them, so every open-boundary chunk in
    this project has been using the plain, uncorrected local-gradient force with no cross-step phi
    warm-start). `apply_correction`: replaces the plain force `-D1[phi]` with `-D1[c0*phi +
    c1*delta_res + c2*apply_laplacian(delta_res,dx)]`, `(c0,c1,c2)` from `kernelsplit.
    refit_composite_ratio(res_local, boxsize_local)` -- targets the ordinary FD-vs-spectral
    (`u*cot(u)`) discretization systematic every FD-gradient PM force carries, computed ONCE per
    chunk (resolution-dependent, refit fresh, never reused across a different res_local/
    boxsize_local). `warm_start_predictor="growth_scaled"`: rescales `(phi,phi_prev)` by
    `D(a_n)/D(a_prev)` at the START of each step (before that step's own field relaxation),
    removing the linear-growth component of the inter-step change so the substep budget only has
    to correct the nonlinear residual. Both default to their OFF/`None` values, preserving every
    existing caller's exact prior behavior (verified bit-identical below).

    `warmstart_step0`/`warmstart_per_step` (ported from the lightcone-specific pipeline's own
    already-validated fix, `lightcone4_run_chunk.py`'s `WARMSTART_STEP0_DEFAULT`/`_PER_STEP_DEFAULT`
    -- found via direct user report of a grid-aligned "plaid" ringing artifact in a raw density-
    field render, invisible to every k-resolved AGGREGATE statistic this project had previously
    used to validate open-boundary chunks). Root cause, identical here: `phi` is warm-started via a
    PERIODIC FFT-Poisson solve (`driver.fft_poisson_solve`, which assumes the local box IS
    periodic), then immediately handed to the genuinely OPEN boundary operator
    (`apply_laplacian_open_xyz`) -- a discontinuous BC-TYPE transition at step 0 that launches a
    transient standing wave; separately, the ghost VALUES themselves also jump discontinuously at
    every later step (updated once per BullFrog step, not continuously), a smaller recurring
    version of the same shock. This function (`checkpointed_multi_chunk.py`'s own core open-
    boundary implementation, used directly by `abacus_chunked_highres_compare.py` and others) never
    received this fix -- confirmed by inspection (no `warmstart` reference anywhere in this file
    before this change) and independently re-confirmed by direct visual inspection of a raw density
    slice from this exact function (`abacus_matched_ic_500mpc_openboundary.py`, same grid-aligned
    combing pattern as the lightcone case). Fix: relax `phi` under THIS STEP's own (open-BC)
    operator for `extra` substeps BEFORE the officially-counted substep budget -- `n==0` removes
    the one-time periodic-warm-start-to-open-BC shock, `n>0` removes the smaller recurring ghost-
    value jump. Default `0/0` preserves every existing caller's exact prior behavior (verified
    bit-identical below); the lightcone pipeline's own already-swept, saturated values (5000/3000 --
    no further gain 5000->20000 or 1000->3000) are the recommended non-default setting."""
    boxsize_local = res_local * bwt.DX
    n_part_full = q_full_flat.shape[0]

    if apply_correction:
        c0, c1, c2 = kernelsplit.refit_composite_ratio(res_local, boxsize_local)
        c0, c1, c2 = float(c0), float(c1), float(c2)
    else:
        c0, c1, c2 = 1.0, 0.0, 0.0

    dtype = jnp.float64
    n_part_local = q_local.shape[0]

    schedule = driver.bullfrog_schedule(cosmo, bwt.A_INI, bwt.A_END, bwt.N_P, dtype_num=64)
    x, pi = driver.initial_state(cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local, bwt.A_INI)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape_local = (res_local,) * 3
    mesh0_local = jnp.zeros(shape_local, dtype=dtype)
    delta0 = scatter(mesh0_local, x, n_part_local, res_local, boxsize_local, dtype_num=64, worder=2,
                     chunk_size=chunk_size_local)
    phi = driver.fft_poisson_solve(delta0, boxsize_local).astype(dtype)
    phi_prev = phi

    idx_x, idx_y, idx_z = wrap_idx(lo_x, hi_x, RS), wrap_idx(lo_y, hi_y, RS), wrap_idx(lo_z, hi_z, RS)
    idx_x_lo, idx_x_hi = int((lo_x - 1) % RS), int(hi_x % RS)
    idx_y_lo, idx_y_hi = int((lo_y - 1) % RS), int(hi_y % RS)
    idx_z_lo, idx_z_hi = int((lo_z - 1) % RS), int(hi_z % RS)

    def make_step(n):
        alpha_n = float(schedule["alpha"][n]); beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n]); ddrift2_n = float(schedule["ddrift2"][n])
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))
        deta_n_val, m_n_val = bwt.subcycle_for_step(cosmo, schedule, n)
        # m_substep_multiplier (this session, testing whether the CFL-determined substep count is
        # enough for the 2LPT-ghost boundary's own low-k content to relax into the interior within
        # this BullFrog step's FIXED elapsed time m_n_val*deta_n_val -- multiplying m and dividing
        # deta by the SAME factor holds that total elapsed time exactly fixed, so this tests
        # numerical-discretization convergence at fixed physical duration, not "more time to
        # relax." Default 1 preserves existing behavior exactly.
        m_n_val = m_n_val * m_substep_multiplier
        deta_n_val = deta_n_val / m_substep_multiplier
        # m_extra_time_multiplier (this session, distinct from m_substep_multiplier above): scales
        # m_n_val WITHOUT touching deta_n_val -- genuinely EXTENDS the field's own elapsed
        # relaxation time within this BullFrog step (deliberately out of sync with the particle
        # kick's own ddrift1_n/ddrift2_n/alpha_n/beta_n, which stay tied to the REAL D/a schedule
        # -- an explicit diagnostic ablation, not a physically consistent alternative dynamics).
        # Tests whether the field, given the SAME (correct) interior source and boundary ghosts,
        # would relax to a DIFFERENT (presumably more converged) state given more wall-clock time
        # to do so -- as opposed to m_substep_multiplier, which only refines the discretization of
        # a FIXED elapsed duration. Default 1 preserves existing behavior exactly.
        m_n_val = m_n_val * m_extra_time_multiplier

        # oracle_phi_tag (this session, "oracle ghosts" test): if set, replaces the ghost SOURCE
        # with the TRUE monolithic reference's own potential at this step (pre-computed and cached
        # by `monolithic_phi_history.build_and_cache_phi_true_history`), in place of the 2LPT
        # prediction below -- loaded EAGERLY here (once per step, in this Python-level closure, not
        # inside the traced `step` function) since it's a plain disk read, not a JAX computation.
        # Isolates boundary-VALUE accuracy (2LPT approximation error at the specific ghost-face
        # locations) from everything else already tested this session (numerics, relaxation time,
        # explicit tidal injection). Diagnostic only -- a real tiled simulation has no access to
        # the monolithic reference. Default `None` preserves exact prior behavior.
        phi_true_n = monolithic_phi_history.load_phi_true(oracle_phi_tag, n) \
            if oracle_phi_tag is not None else None

        # precomputed_ghost_tag (this session, speed optimization following
        # `profile_chunk_timing_breakdown.py`'s finding that the ghost computation below -- a full
        # 512^3/134M-particle 2LPT scatter + FFT-Poisson solve -- costs ~27% of a chunk's total
        # time and is IDENTICAL across all 8 chunks for a given step (a pure function of the
        # step's own D_mid/E_mid, not of which chunk is being processed). If set, loads a per-step
        # cache built ONCE by `build_2lpt_ghost_history.build_and_cache_2lpt_ghost_history` (shared
        # across all 8 chunks of a run) instead of recomputing it here -- mathematically identical
        # to the default computation, not a diagnostic substitution (unlike `oracle_phi_tag`, which
        # loads the TRUE field instead). Mutually exclusive with `oracle_phi_tag` in practice (both
        # bypass the same computation for different reasons); `oracle_phi_tag` takes priority if
        # somehow both are set. Default `None` preserves exact prior behavior.
        phi_ghost_n = build_2lpt_ghost_history.load_2lpt_ghost(precomputed_ghost_tag, n) \
            if (precomputed_ghost_tag is not None and oracle_phi_tag is None) else None

        def step(x, pi, phi, phi_prev, gp_flat, gm_flat):
            if warm_start_predictor == "growth_scaled":
                a_n = float(schedule["all_a"][n + 1])
                a_prev = float(schedule["all_a"][n])
                gscale = forcesplit.growth_D(cosmo, a_n) / forcesplit.growth_D(cosmo, a_prev)
                phi = phi * gscale
                phi_prev = phi_prev * gscale
            elif warm_start_predictor is not None:
                raise ValueError(f"unknown warm_start_predictor: {warm_start_predictor!r}")

            x_mid = x + ddrift1_n * pi
            mesh0_local_ = jnp.zeros(shape_local, dtype=dtype)
            delta_actual = scatter(mesh0_local_, x_mid, n_part_local, res_local, boxsize_local,
                                   dtype_num=64, worder=2, chunk_size=chunk_size_local)

            if oracle_phi_tag is not None:
                phi_for_ghosts = phi_true_n
            elif precomputed_ghost_tag is not None:
                phi_for_ghosts = phi_ghost_n
            else:
                x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_flat, gm_flat)
                mesh0_super = jnp.zeros((RS,) * 3, dtype=dtype)
                delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, RS, bwt.BOXSIZE_SUPER,
                                          dtype_num=64, worder=2, chunk_size=chunk_size_full)
                phi_for_ghosts = driver.fft_poisson_solve(delta_2lpt_full, bwt.BOXSIZE_SUPER)
            ghosts = {
                "x_lo": phi_for_ghosts[idx_x_lo][idx_y][:, idx_z],
                "x_hi": phi_for_ghosts[idx_x_hi][idx_y][:, idx_z],
                "y_lo": phi_for_ghosts[idx_x][:, idx_y_lo][:, idx_z],
                "y_hi": phi_for_ghosts[idx_x][:, idx_y_hi][:, idx_z],
                "z_lo": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_lo],
                "z_hi": phi_for_ghosts[idx_x][:, idx_y][:, :, idx_z_hi],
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

            # Warm-start relaxation (see this function's own docstring for the full derivation):
            # relax phi under THIS step's own open-BC operator BEFORE the officially-counted
            # substep budget, using the SAME substep_body/ghosts/delta_res_frozen this step already
            # computed above -- n==0 removes the periodic-warm-start-to-open-BC shock, n>0 removes
            # the smaller recurring ghost-value jump. Default 0/0 is an exact no-op.
            extra = warmstart_step0 if n == 0 else warmstart_per_step
            phi_ws, phi_prev_ws = phi, phi_prev
            if extra > 0:
                (phi_ws, phi_prev_ws), _ = jax.lax.scan(substep_body, (phi, phi_prev), None,
                                                        length=extra)

            # This substep loop was previously a plain eager Python `for`, unlike
            # `driver.field_subcycle`'s own analogous loop (already `jax.lax.scan`-based) -- a
            # real, pre-existing inefficiency (not introduced this session, confirmed by timing
            # both this function and the untouched independent `multi_chunk_tiling.
            # run_open_buffered_subbox_general`, which shares the same eager pattern): at
            # RES_SUB_CORE=128 (production-representative scale), a single chunk took ~14-20s
            # warm, dominated by eager-dispatch overhead accumulated over hundreds of Python-level
            # loop iterations, not the actual FLOPs (an SpMV at this resolution moves tens of MB).
            # `jax.lax.scan` compiles the WHOLE substep loop into one XLA program, dispatched once.
            (phi_c, phi_prev_c), _ = jax.lax.scan(substep_body, (phi_ws, phi_prev_ws), None,
                                                  length=m_n_val)

            if apply_correction:
                Ls = apply_laplacian(delta_res_frozen, bwt.DX)
                phi_corrected = c0 * phi_c + c1 * delta_res_frozen + c2 * Ls
            else:
                phi_corrected = phi_c
            acc_grid = [-gradient(phi_corrected, bwt.DX, axis=ax) for ax in range(3)]
            A_mid = jnp.stack([gather(acc_grid[ax], x_mid, n_part_tot=n_part_local, res=res_local,
                                      boxsize=boxsize_local, dtype_num=64, worder=2,
                                      chunk_size=chunk_size_local)
                              for ax in range(3)], axis=-1)

            if tidal_smoothing_scale is not None:
                # Explicit large-scale TIDAL FIELD correction (this session, testing the
                # twenty-fourth session's own leading candidate for the res_super=512 low-k P(k)
                # floor that neither field-solver numerics nor relaxation time could close): the
                # OPEN chunk's own boundary condition pins phi's VALUE at the 6 faces, which a
                # fully-converged elliptic relaxation transmits into the interior exactly for the
                # chunk's own accurately-known local source -- but nothing in this architecture
                # otherwise injects the EXTERNAL (super-chunk-scale) tidal field into the
                # PARTICLES' own equations of motion directly, only into the field boundary values.
                # `_tidal_tensor_from_phi` computes that field's second derivative (smoothed to
                # exclude the chunk's own local self-gravity, already handled by the interior
                # solve) at the chunk's center; the resulting acceleration is LINEAR in each
                # particle's own offset from that center -- the standard "separate universe" /
                # zoom-simulation tidal-injection term. Added here (not folded into A_mid's own
                # gather) since it acts identically on every particle regardless of position within
                # the chunk, unlike the local force. Default `None` (off) preserves exact prior
                # behavior for every existing caller.
                tidal_tensor = _tidal_tensor_from_phi(phi_for_ghosts, bwt.DX, idx_x, idx_y, idx_z,
                                                      tidal_smoothing_scale)
                x_center_local = (res_local // 2) * bwt.DX
                a_tidal = -jnp.einsum("ij,pj->pi", tidal_tensor, x_mid - x_center_local)
                A_mid = A_mid + a_tidal

            pi1 = alpha_n * pi + beta_n * A_mid
            x1 = x_mid + ddrift2_n * pi1
            return x1, pi1, phi_c, phi_prev_c
        return jax.checkpoint(step) if use_checkpoint else step

    for n in range(bwt.N_P):
        step_fn = make_step(n)
        x, pi, phi, phi_prev = step_fn(x, pi, phi, phi_prev, gp_full_flat, gm_full_flat)

    return x.reshape(-1, 3), n_part_local, boxsize_local, res_local
