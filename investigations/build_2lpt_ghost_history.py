"""Precomputes and caches the 2LPT-predicted ghost potential `phi_2lpt_full` for each of the 6
BullFrog steps, ONCE per buffer-width/tag config -- this session's speed optimization, following
`profile_chunk_timing_breakdown.py`'s finding that the ghost computation (2LPT displacement of all
134M super-box particles + a full 512^3 scatter + FFT-Poisson solve) costs ~9.7s/chunk (27% of a
chunk's total time) and is IDENTICAL across all 8 chunks for a given step (it depends only on the
step's own growth factor D_mid/E_mid, not on which chunk is being processed) -- currently
recomputed independently and redundantly by all 8 chunks, 48 total full-superbox FFT-Poisson
solves per buffer-width run when only 6 (shared) are actually necessary.

Unlike `monolithic_phi_history.py`'s oracle-ghost history (which needs the ACTUAL evolving
particle positions from a full BullFrog dynamics loop, since it caches the TRUE density), this is
MUCH cheaper to build: `x_2lpt_full = q_full_flat + psi_2lpt(D_mid, E_mid, ...)` is a pure function
of the KNOWN BullFrog schedule's own D_mid at each step -- no dynamics loop needed, no particle
state to track, just 6 independent analytic-displacement + scatter + FFT-Poisson-solve calls.

Loads/reuses the SAME per-step-cache convention (`load_phi_true`/`phi_true_{tag}_step{n}.npy`
naming from `monolithic_phi_history.py`) so `checkpointed_multi_chunk.py`'s existing
`oracle_phi_tag` load-from-cache mechanism can be reused UNCHANGED for this legitimate,
non-diagnostic, mathematically-identical-to-the-default performance optimization -- see the new
`precomputed_ghost_tag` parameter there, which is functionally identical to `oracle_phi_tag`
(same loader) but semantically distinct (a cached, shared, EXACT reproduction of the default 2LPT
ghost computation, not a diagnostic substitution of the true field) and uses a DIFFERENT cache
filename prefix (`phi_2lptghost_*`, not `phi_true_*`) to avoid any risk of confusing the two.
"""
import gc
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import scatter

from hyppm import forcesplit
from hyppm.driver import bullfrog_schedule, fft_poisson_solve

from monolithic_phi_history import CACHE_DIR


def _cache_path(tag, n):
    return CACHE_DIR / f"phi_2lptghost_{tag}_step{n}.npy"


def build_and_cache_2lpt_ghost_history(tag, cosmo, q_full_flat, gp_full_flat, gm_full_flat,
                                       boxsize_super, res_super, a_ini, a_end, n_bullfrog_steps,
                                       chunk_size_full=None):
    """Computes phi_2lpt_full for every BullFrog step's own D_mid/E_mid and caches each to disk
    immediately. Skips entirely if all n_bullfrog_steps files are already cached (same resumable
    convention as every other per-step cache in this project)."""
    cache_paths = [_cache_path(tag, n) for n in range(n_bullfrog_steps)]
    if all(p.exists() for p in cache_paths):
        print(f"    ... 2LPT ghost history for tag={tag} already cached, skipping")
        return

    dtype = jnp.float64
    n_part_full = q_full_flat.shape[0]
    schedule = bullfrog_schedule(cosmo, a_ini, a_end, n_bullfrog_steps, dtype_num=64)

    for n in range(n_bullfrog_steps):
        t0 = time.time()
        D_mid = 0.5 * (schedule["all_D"][n] + schedule["all_D"][n + 1])
        E_mid = forcesplit.growth_E(cosmo, forcesplit.a_of_D(cosmo, D_mid))

        x_2lpt_full = q_full_flat + forcesplit.psi_2lpt(D_mid, E_mid, gp_full_flat, gm_full_flat)
        mesh0_super = jnp.zeros((res_super,) * 3, dtype=dtype)
        delta_2lpt_full = scatter(mesh0_super, x_2lpt_full, n_part_full, res_super, boxsize_super,
                                  dtype_num=64, worder=2, chunk_size=chunk_size_full)
        phi_2lpt_full = fft_poisson_solve(delta_2lpt_full, boxsize_super).astype(dtype)
        onp.save(cache_paths[n], onp.asarray(phi_2lpt_full))
        del x_2lpt_full, delta_2lpt_full, phi_2lpt_full
        print(f"    ... [{tag}] phi_2lptghost step {n} cached, {time.time()-t0:.1f}s")
        gc.collect()
        # Deliberately NOT calling jax.clear_caches() here (unlike monolithic_phi_history.py's
        # analogous loop, which this file was structurally modeled on): clear_caches() wipes JAX's
        # compiled-program cache, forcing scatter/fft_poisson_solve to recompile from scratch on
        # EVERY step even though all 6 steps share identical shapes/dtypes -- measured directly to
        # cost ~4-4.7s/step here (vs ~1.3-1.5s/step once removed), completely defeating this
        # function's own purpose (a shared, fast, one-time computation). Safe to omit: this
        # function's own peak memory (~15-20GB: the caller's already-resident flat kernels plus one
        # temporary x_2lpt_full/delta_2lpt_full/phi_2lpt_full) has real headroom under this node's
        # 40GB ceiling, unlike the tighter contexts (e.g. `monolithic_phi_history.py`'s own evolving
        # x/pi particle state) where clear_caches() earned its cost elsewhere in this project.


_LOADED_CACHE = {}


def load_2lpt_ghost(tag, n):
    """In-process memoized load: without this, `checkpointed_multi_chunk.py`'s per-step,
    per-CHUNK call to this function would re-read the SAME ~1GB array from disk (and re-transfer
    host-to-device) once per BullFrog step for EVERY chunk -- 48 redundant disk reads + H2D
    transfers per buffer-width run, defeating the whole point of precomputing the ghost history
    (measured directly: this alone kept per-chunk time close to the un-cached baseline, even after
    eliminating the actual redundant scatter+FFT compute). Caching the already-uploaded JAX device
    array in-process (keyed by (tag, n)) means only the FIRST chunk's first reference to a given
    step pays disk+transfer cost; all 7 remaining chunks get a free, already-GPU-resident array.
    Six arrays x ~1.07GB = ~6.4GB kept resident for the life of the process -- affordable headroom
    at this node's 40GB ceiling, verified not to reintroduce the OOM issues `jax.clear_caches()`
    elsewhere in this project exists to prevent (no such call happens in this hot path)."""
    key = (tag, n)
    if key not in _LOADED_CACHE:
        _LOADED_CACHE[key] = jnp.asarray(onp.load(_cache_path(tag, n)))
    return _LOADED_CACHE[key]
