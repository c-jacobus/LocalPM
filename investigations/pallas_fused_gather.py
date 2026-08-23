"""A hand-written Pallas-Triton kernel that fuses CIC weight computation directly into a
multi-channel gather: the 8-neighbor indices and kernel weights are computed INSIDE the kernel
body and never round-trip through HBM at all (unlike `fused_scatter_gather.py`'s earlier
"compute weights once, store, reuse" fork, which still writes+reads the weight/index arrays once
each -- just fewer times than the 4x-redundant original). This module is CIC-only (worder=2
hardcoded), per this project's own "CIC deposition only" non-negotiable, and matches
`discodj.core.scatter_and_gather.scatter_or_gather_core`'s own gather formulas exactly (see that
file's `comoving_to_grid_space`, `cic_kernel`, `get_stencil(dim=3, worder=2)`).

Environment note (see CLAUDE.md/session instructions): `backend="triton"` is required for
`pallas_call` on this node -- the default "mosaic_gpu" GPU lowering has strict tiling constraints
that a gather/scatter kernel like this one violates immediately.

Key Pallas-Triton constraint discovered while building this (not documented anywhere obvious):
every intermediate array inside the kernel body must have a shape whose *size is a power of 2* --
a (BLOCK_N, 8, 3)-shaped intermediate (neighbors x channels) fails to lower with "must be a power
of 2" even though BLOCK_N, 8, and 3 individually look innocuous (24 is not a power of 2, and
neither is the flattened (BLOCK_N*8*3)). Fix: never materialize a channel axis inside the kernel
at all -- loop over channels in plain Python (unrolled at trace time, since the channel count is
static), so every live array in the kernel is 1D of shape (BLOCK_N,), always a power of 2 by
construction (BLOCK_N is chosen to be one).
"""
import jax
import jax.numpy as jnp
import numpy as onp
import jax.experimental.pallas as pl

__all__ = ["fused_gather", "fused_gather_multi"]


def _pad_to_multiple(x, block_n):
    n = x.shape[0]
    n_pad = (-n) % block_n
    if n_pad == 0:
        return x, n
    pad_width = [(0, n_pad)] + [(0, 0)] * (x.ndim - 1)
    return jnp.pad(x, pad_width), n


def _make_gather_kernel(res, boxsize, n_channels, dtype):
    boxsize = float(boxsize)
    res_i = int(res)

    def kernel(px_ref, py_ref, pz_ref, mesh_ref, out_ref):
        # NOTE: positions are passed as 3 SEPARATE 1D arrays, not one (BLOCK_N, 3) array --
        # loading a (BLOCK_N, 3) block as a single tensor hits the Triton lowering's
        # power-of-2-size constraint (BLOCK_N*3 is not a power of 2 for BLOCK_N a power of 2).
        px = px_ref[...]
        py = py_ref[...]
        pz = pz_ref[...]

        gx = jnp.mod(px, boxsize) / boxsize * res_i
        gy = jnp.mod(py, boxsize) / boxsize * res_i
        gz = jnp.mod(pz, boxsize) / boxsize * res_i

        ix0f = jnp.floor(gx)
        iy0f = jnp.floor(gy)
        iz0f = jnp.floor(gz)

        fx = gx - ix0f
        fy = gy - iy0f
        fz = gz - iz0f

        # CIC weights: w(offset=0) = 1 - frac, w(offset=1) = frac (exactly cic_kernel(abs_diff)
        # for abs_diff in [0, 1], the only range that ever occurs for the two CIC neighbors)
        wx = (1.0 - fx, fx)
        wy = (1.0 - fy, fy)
        wz = (1.0 - fz, fz)

        ix0 = ix0f.astype(jnp.int32)
        iy0 = iy0f.astype(jnp.int32)
        iz0 = iz0f.astype(jnp.int32)

        ix = (jnp.mod(ix0, res_i), jnp.mod(ix0 + 1, res_i))
        iy = (jnp.mod(iy0, res_i), jnp.mod(iy0 + 1, res_i))
        iz = (jnp.mod(iz0, res_i), jnp.mod(iz0 + 1, res_i))

        for c in range(n_channels):
            acc = jnp.zeros_like(gx)
            for ax in (0, 1):
                for ay in (0, 1):
                    for az in (0, 1):
                        w = wx[ax] * wy[ay] * wz[az]
                        flat_idx = ((ix[ax] * res_i + iy[ay]) * res_i + iz[az]) * n_channels + c
                        acc = acc + w * mesh_ref[flat_idx]
            out_ref[:, c] = acc

    return kernel


def fused_gather_multi(mesh, positions, res, boxsize, block_n=64):
    """Fused CIC gather of a multi-channel mesh (res, res, res, C) at `positions`, computing the
    CIC weights/indices inside the Pallas kernel (never materialized in HBM).

    :param mesh: (res, res, res, C) array (any C >= 1)
    :param positions: (n_part, 3) comoving positions
    :param res: mesh linear resolution
    :param boxsize: box size (comoving units, DISCO-DJ convention)
    :param block_n: particles processed per Pallas program (must divide evenly after padding;
        power of 2 recommended -- required for the Triton lowering's own power-of-2 constraint)
    :return: (n_part, C) gathered values (or (n_part,) if mesh is 3D / C implicit 1)
    """
    dtype = positions.dtype
    is_scalar_field = (mesh.ndim == 3)
    mesh_c = mesh[..., None] if is_scalar_field else mesh
    n_channels = mesh_c.shape[-1]
    assert mesh_c.shape[:3] == (res, res, res)

    mesh_flat = jnp.reshape(mesh_c, (-1,))  # contiguous reshape, no-op under XLA

    pos_padded, n_part = _pad_to_multiple(positions, block_n)
    n_padded = pos_padded.shape[0]
    px = pos_padded[:, 0]
    py = pos_padded[:, 1]
    pz = pos_padded[:, 2]
    grid = (n_padded // block_n,)

    kernel = _make_gather_kernel(res, boxsize, n_channels, dtype)

    out_padded = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec((block_n, n_channels), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n_padded, n_channels), dtype),
        backend="triton",
    )(px, py, pz, mesh_flat)

    out = out_padded[:n_part]
    return out[:, 0] if is_scalar_field else out


def fused_gather(mesh, positions, res, boxsize, block_n=64):
    """Single-channel convenience wrapper around `fused_gather_multi` (mesh shape (res,res,res))."""
    return fused_gather_multi(mesh, positions, res, boxsize, block_n=block_n)
