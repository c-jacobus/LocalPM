"""Chunk_size-threaded duplicates of `kernelsplit.long_range_force_matched` and
`kernelsplit.short_range_acceleration` (this session, testing whether reviving the range-based
split closes some of the pmwd speed gap) -- needed because neither function exposes DISCO-DJ's own
`chunk_size` parameter for their internal `gather` calls, and at res_pm=512 (134M particles) an
unchunked `gather` reproducibly OOMs a 40GB A100 (caught directly this session: "Failed to
allocate request for 6.75GiB" inside `long_range_force_matched`'s own gather).

Duplicated rather than editing `hyppm/kernelsplit.py` directly, per this project's own established
convention (validated core modules are never edited for a new experimental need -- see
`run_no_split_chunked.py`'s own docstring for the precedent this follows). Verify against the
original, unchunked functions at a small resolution before trusting this for anything, exactly as
`verify_run_no_split_chunked.py` did for the analogous `run_no_split` duplicate.
"""
import jax.numpy as jnp

from discodj.core.scatter_and_gather import gather
from discodj.core.grids import get_fourier_grid

from hyppm import kernelsplit


def long_range_force_matched_chunked(delta, boxsize, dx, mu, pos, res, n_part_tot, dtype_num=64,
                                     worder=2, chunk_size=None):
    """Identical to `kernelsplit.long_range_force_matched`, with `chunk_size` threaded into the
    final `gather` call (the only unchunked scatter/gather in that function)."""
    G_long_hat, _ = kernelsplit.screened_split_kernels(delta.shape, boxsize, dx, mu, dtype_num=dtype_num)
    shape = delta.shape
    k_vecs = get_fourier_grid(shape, boxsize=boxsize, sparse_k_vecs=True, full=False,
                              relative=False, dtype_num=dtype_num, with_jax=True)["k_vecs"]
    fphi = G_long_hat * jnp.fft.rfftn(delta)
    grids = [-jnp.fft.irfftn(kernelsplit.D1_symbol(kv, dx) * fphi, s=shape) for kv in k_vecs]
    return jnp.stack([
        gather(grids[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
              dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
        for ax in range(len(k_vecs))
    ], axis=-1)


def short_range_acceleration_chunked(phi_short, pos, dx, boxsize, res, dtype_num=64, worder=2,
                                     chunk_size=None):
    """Identical to `kernelsplit.short_range_acceleration`, with `chunk_size` threaded into
    `gather`."""
    from hyppm.operators import gradient
    dim = phi_short.ndim
    n_part_tot = pos.shape[0]
    acc_grid = [-gradient(phi_short, dx, axis=ax) for ax in range(dim)]
    return jnp.stack([
        gather(acc_grid[ax], pos, n_part_tot=n_part_tot, res=res, boxsize=boxsize,
              dtype_num=dtype_num, worder=worder, chunk_size=chunk_size)
        for ax in range(dim)
    ], axis=-1)
