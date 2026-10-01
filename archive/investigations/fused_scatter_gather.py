"""Surgical fork of DISCO-DJ's `scatter_or_gather_core` (`discodj/core/scatter_and_gather.py`),
per the user's own explicit follow-up to the survey: `run_no_split`'s own per-BullFrog-step force
channel calls 1 scatter (density deposit) + 3 gathers (one per force component) at the SAME
particle positions (`x_mid`) -- each of those 4 calls independently recomputes the SAME CIC
kernel weights and neighbor-cell indices from `x_mid` (the position->grid-space conversion, floor,
8-neighbor stencil offset, `cic_kernel` weight product, and periodic wrap). This module computes
those weights/indices ONCE per step and reuses them: once for the scatter, and once for a FUSED
multi-channel gather that reads all 3 force components in a single pass instead of 3 separate
ones.

CIC-ONLY (worder=2 hardcoded): DISCO-DJ's own `get_stencil`/`kernel_functions` support TSC/PCS
too, but this project's own "CIC deposition only" non-negotiable means there is no reason to
generalize beyond CIC here.

Every piece below is checked against DISCO-DJ's own `scatter`/`gather` before being trusted --
this is exactly the kind of surgical, easy-to-get-subtly-wrong reimplementation (floor/mod/stencil
index arithmetic) that needs a real regression check, not a read-through.
"""
import jax
import jax.numpy as jnp
import numpy as onp

from discodj.core.scatter_and_gather import comoving_to_grid_space

__all__ = ["compute_cic_weights", "scatter_with_weights", "gather_multi_with_weights"]


def _stencil_3d(dtype):
    """CIC (worder=2) stencil in 3D: 8 neighbor offsets, each axis in {0, 1} -- identical to
    DISCO-DJ's own `get_stencil(dim=3, dtype=dtype, worder=2)`."""
    baselist = [0, 1]
    offsets = onp.array([[i, j, k] for i in baselist for j in baselist for k in baselist], dtype=dtype)
    return offsets[None]  # shape (1, 8, 3)


def _cic_kernel(abs_diff):
    return jnp.where(abs_diff > 1.0, 0.0, 1.0 - abs_diff)


def compute_cic_weights(pos, res, boxsize, dtype_num=64):
    """Compute the CIC neighbor-cell indices and kernel weights ONCE, to be reused across a
    scatter and any number of gathers at the same positions.

    :param pos: particle positions, shape (n_part, 3), comoving coordinates
    :param res: mesh resolution (linear)
    :param boxsize: box size (comoving units, same convention as `discodj.core.scatter_and_gather`)
    :param dtype_num: 32 or 64
    :return: (neighbor_coords, kernel) -- neighbor_coords shape (n_part, 8, 3) int32, already
        periodically wrapped into [0, res); kernel shape (n_part, 8) float, the CIC weight for
        each of the 8 neighbor cells (sums to 1.0 per particle)
    """
    dtype = getattr(jnp, f"float{dtype_num}")
    n_part = pos.shape[0]
    stencil_dtype = jnp.int16 if int(n_part ** (1 / 3)) <= 32767 else jnp.int32

    grid_pos = comoving_to_grid_space(pos, res, boxsize, with_jax=True).astype(dtype)
    grid_pos = jnp.expand_dims(grid_pos, 1)  # (n_part, 1, 3)

    stencil = jnp.asarray(_stencil_3d(onp.int64), dtype=stencil_dtype)  # (1, 8, 3)
    int_coord = jnp.floor(grid_pos).astype(stencil_dtype)  # CIC (worder=2, even) uses floor
    neighbor_coords = int_coord + stencil  # (n_part, 8, 3)

    abs_diff = jnp.abs(grid_pos - neighbor_coords)
    kernel = jnp.prod(_cic_kernel(abs_diff), axis=-1)  # (n_part, 8)

    neighbor_coords = jnp.mod(neighbor_coords, res)
    return neighbor_coords, kernel


def scatter_with_weights(mesh, neighbor_coords, kernel, chunk_size=None):
    """Scatter-add `kernel` into `mesh` at `neighbor_coords` (precomputed by `compute_cic_weights`).
    Reproduces `discodj.core.scatter_and_gather.scatter`'s own core `lax.scatter_add` call exactly
    (same `ScatterDimensionNumbers`), just skipping the weight/index (re)computation.
    `chunk_size` bounds peak memory the same way DISCO-DJ's own chunking does (verified this
    session to have no measurable effect on speed at the resolutions tested -- kept for memory
    safety only, not a speed lever).
    """
    n_part, n_ngbs, dim = neighbor_coords.shape
    if chunk_size is None:
        chunk_size = n_part
    n_chunks = int(onp.ceil(n_part / chunk_size))

    dnums = jax.lax.ScatterDimensionNumbers(
        update_window_dims=(),
        inserted_window_dims=tuple(range(dim)),
        scatter_dims_to_operand_dims=tuple(range(dim)))

    nc = neighbor_coords.reshape(n_chunks, -1, n_ngbs, dim)
    kw = kernel.reshape(n_chunks, -1, n_ngbs)

    def body(m, x):
        nc_chunk, kw_chunk = x
        m = jax.lax.scatter_add(m, nc_chunk, kw_chunk, dnums, mode="drop")
        return m, None

    mesh, _ = jax.lax.scan(body, mesh, (nc, kw))
    return mesh


def gather_multi_with_weights(mesh_multi, neighbor_coords, kernel, chunk_size=None):
    """Fused multi-channel gather: reads ALL channels of `mesh_multi` (shape (res,res,res,C)) at
    `neighbor_coords`, weights by `kernel`, sums over the 8 neighbors, in ONE pass -- reproduces
    calling DISCO-DJ's own `gather()` once per channel exactly, but computing the CIC weights only
    once (via `compute_cic_weights`) and reading all C channels together instead of C separate
    scan passes.

    :param mesh_multi: shape (res, res, res, C)
    :return: shape (n_part, C)
    """
    n_part, n_ngbs, dim = neighbor_coords.shape
    if chunk_size is None:
        chunk_size = n_part
    n_chunks = int(onp.ceil(n_part / chunk_size))

    nc = neighbor_coords.reshape(n_chunks, -1, n_ngbs, dim)
    kw = kernel.reshape(n_chunks, -1, n_ngbs)

    def body(carry, x):
        nc_chunk, kw_chunk = x
        index_tuple = tuple(jnp.split(nc_chunk, dim, axis=-1))  # 3x (chunk, n_ngbs, 1)
        gathered = mesh_multi[index_tuple][..., 0, :]  # (chunk, n_ngbs, C)
        out = jnp.sum(gathered * kw_chunk[..., None], axis=-2)  # (chunk, C)
        return carry, out

    _, out = jax.lax.scan(body, None, (nc, kw))
    return out.reshape(n_part, -1)
