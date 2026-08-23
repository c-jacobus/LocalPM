"""Builds and caches the TRUE monolithic reference's own potential at each BullFrog step's
mid-point position (`x_mid`), for the "oracle ghosts" test (this session, continuing the
tidal-tensor correction's own refined conclusion: the boundary CONDITION mechanism for
transmitting large-scale information into an open chunk is sound in principle -- a linear
external field is an exact solution of the discrete Laplacian, so a correctly-valued Dirichlet
boundary already transmits it given enough relaxation -- so the remaining suspect is the boundary
VALUES themselves: `phi_2lpt_full`, an FFT-Poisson solve of the ANALYTIC 2LPT-predicted density,
evaluated at the SAME growth factor as each BullFrog step. Bare 2LPT matches the TRUE field well
in an ensemble/power-spectrum sense at k_F (`diagnose_2lpt_fundamental_mode.py`), but that does
NOT guarantee the SPECIFIC boundary-face pixel values used as ghosts are equally accurate --
2LPT's own approximation error is generically larger at more nonlinear scales, and the SPECIFIC
locations sampled for ghosts could carry real, position-specific error invisible to a global P(k)
comparison.

This "oracle" test replaces ONLY the ghost SOURCE -- the TRUE monolithic density at x_mid,
FFT-Poisson-solved exactly (matching `phi_2lpt_full`'s own construction method, so this isolates
DENSITY-SOURCE accuracy [2LPT vs. true] specifically, not the solve method) -- while leaving
everything else (chunk's own local dynamics, source, field solver) unchanged. This is explicitly
a diagnostic upper-bound test: a real tiled simulation could never have access to the monolithic
reference's own trajectory, so this is not a proposed production fix, only a way to isolate
whether boundary-VALUE accuracy is the remaining bottleneck.

Duplicates `driver.run_no_split`'s own loop (same schedule, same dynamics) -- NOT
`run_no_split_chunked.py`'s copy, reused directly here via import, since this file's own NEW
addition is purely the extra per-step phi_true snapshot, layered on top of that already-verified,
chunk_size-aware implementation.
"""
import gc
import os
import time
from pathlib import Path

import numpy as onp
import jax
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter

from hyppm import hyperbolic
from hyppm.driver import bullfrog_schedule, subcycle_counts, initial_state, fft_poisson_solve

CACHE_DIR = Path(os.environ.get("SCRATCH", "/tmp")) / "hyppm_runs" / "multichunk_ic_cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)


def build_and_cache_phi_true_history(tag, cosmo, q, grad_phi_ini, grad_inv_mu2, boxsize, res_pm,
                                     a_ini, a_end, n_bullfrog_steps, cs, tau, chunk_size=None):
    """Runs the SAME monolithic dynamics as `run_no_split_chunked` (same schedule, same source,
    same field solver), but at each BullFrog step ALSO CIC-deposits x_mid onto the res_pm mesh and
    FFT-Poisson-solves it (an exact elliptic solve of the TRUE density, matching how
    `phi_2lpt_full` is built from the analytic 2LPT density) -- caching each step's phi_true to
    disk IMMEDIATELY (not held all N_P at once in GPU memory) under
    `phi_true_{tag}_step{n}.npy`. Returns nothing; caller re-loads from disk as needed. Skips
    entirely if all N_P files are already cached (resumable, same convention as the IC/mono/chunk
    caches elsewhere this session)."""
    cache_paths = [CACHE_DIR / f"phi_true_{tag}_step{n}.npy" for n in range(n_bullfrog_steps)]
    if all(p.exists() for p in cache_paths):
        print(f"    ... phi_true history for tag={tag} already cached, skipping")
        return

    dx = boxsize / res_pm
    dtype = jnp.float64
    n_part_tot = q.shape[0]

    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=64)
    m_n, deta_n = subcycle_counts(cosmo, schedule["all_a"], dx, cs, safety=0.9)

    x, pi = initial_state(cosmo, q, grad_phi_ini, grad_inv_mu2, a_ini)
    x, pi = x.astype(dtype), pi.astype(dtype)

    shape = (res_pm,) * 3
    mesh0 = jnp.zeros(shape, dtype=dtype)
    delta0 = scatter(mesh0, x, n_part_tot, res_pm, boxsize, dtype_num=64, worder=2, chunk_size=chunk_size)
    phi = fft_poisson_solve(delta0, boxsize).astype(dtype)
    phi_prev = phi

    from hyppm import kernelsplit
    from run_no_split_chunked import short_range_acceleration_chunked

    for n in range(n_bullfrog_steps):
        t0 = time.time()
        alpha_n = float(schedule["alpha"][n])
        beta_n = float(schedule["beta"][n])
        ddrift1_n = float(schedule["ddrift1"][n])
        ddrift2_n = float(schedule["ddrift2"][n])

        x_mid = x + ddrift1_n * pi
        mesh0 = jnp.zeros(shape, dtype=dtype)
        delta_actual = scatter(mesh0, x_mid, n_part_tot, res_pm, boxsize, dtype_num=64, worder=2,
                               chunk_size=chunk_size)

        # Advance the REAL dynamics first (identical peak memory to the non-oracle
        # `run_no_split_chunked`, already validated to fit on this 40GB node) -- the extra ORACLE
        # FFT-Poisson solve below is deferred until AFTER x_mid/the old phi_prev are no longer
        # needed, since doing it mid-loop (its own forward+inverse-FFT temporaries stacked on top
        # of x_mid/phi/phi_prev/delta_actual all still live) pushed past the ceiling that the
        # original mono run never hit. Reordering doesn't change phi_true_n's VALUE (delta_actual
        # already captured the density at this step's x_mid), only when it's computed.
        from hyppm.driver import field_subcycle
        phi, phi_prev = field_subcycle(phi, phi_prev, delta_actual, dx, deta_n[n], cs, tau, m_n[n])
        A_mid = short_range_acceleration_chunked(phi, x_mid, dx, boxsize, res_pm, dtype_num=64,
                                                 worder=2, chunk_size=chunk_size)
        pi1 = alpha_n * pi + beta_n * A_mid
        x1 = x_mid + ddrift2_n * pi1
        x, pi = x1, pi1
        del x_mid
        gc.collect()
        jax.clear_caches()

        # The ORACLE snapshot: exact FFT-Poisson solve of the TRUE density at this step's x_mid --
        # matches phi_2lpt_full's own construction method exactly, isolating density-source
        # accuracy (2LPT vs true) from everything else.
        phi_true_n = fft_poisson_solve(delta_actual, boxsize).astype(dtype)
        onp.save(cache_paths[n], onp.asarray(phi_true_n))
        del phi_true_n, delta_actual
        print(f"    ... [{tag}] phi_true step {n} cached, {time.time()-t0:.1f}s")
        gc.collect()
        jax.clear_caches()


def load_phi_true(tag, n):
    return jnp.asarray(onp.load(CACHE_DIR / f"phi_true_{tag}_step{n}.npy"))
