"""Hand-written Pallas-Triton CIC scatter (density deposit), the harder companion to
`pallas_fused_gather.py`: multiple particles can land in the same cell, so this needs atomic adds
(`jax.experimental.pallas.triton.atomic_add`) rather than the simple independent-read gather.
Same "compute weights/indices inside the kernel, never materialize them in HBM" mechanism as the
gather kernel; CIC-only (worder=2), matching `discodj.core.scatter_and_gather.scatter`'s own
formulas and its `delta = raw/rhomean - 1.0` normalization convention exactly (weight=None case).

In-place accumulation is done via `pallas_call`'s own `input_output_aliases` (aliasing the
caller-supplied initial mesh input directly to the kernel's output ref) -- this is what lets the
kernel `atomic_add` directly onto the SAME buffer the caller passed in (matching DISCO-DJ's own
`lax.scatter_add(m, ...)`, which also accumulates onto a caller-provided carry mesh, typically
`jnp.zeros(...)` for a fresh density deposit).
"""
import jax
import jax.numpy as jnp
import numpy as onp
import jax.experimental.pallas as pl
import jax.experimental.pallas.triton as plt

__all__ = ["fused_scatter_raw", "fused_scatter"]


def _pad_particles(x, block_n):
    n = x.shape[0]
    n_pad = (-n) % block_n
    if n_pad == 0:
        return x, n
    pad_width = [(0, n_pad)] + [(0, 0)] * (x.ndim - 1)
    # pad with a large out-of-range comoving position that we mask out inside the kernel via a
    # zero weight, NOT via periodic wrap (which would land it inside the box and corrupt a real
    # cell) -- see the `valid` mask below.
    return jnp.pad(x, pad_width), n


def _make_scatter_kernel(res, boxsize):
    boxsize = float(boxsize)
    res_i = int(res)

    def kernel(px_ref, py_ref, pz_ref, valid_ref, mesh_in_ref, out_ref):
        px = px_ref[...]
        py = py_ref[...]
        pz = pz_ref[...]
        valid = valid_ref[...]  # 1.0 for real particles, 0.0 for padding

        gx = jnp.mod(px, boxsize) / boxsize * res_i
        gy = jnp.mod(py, boxsize) / boxsize * res_i
        gz = jnp.mod(pz, boxsize) / boxsize * res_i

        ix0f = jnp.floor(gx)
        iy0f = jnp.floor(gy)
        iz0f = jnp.floor(gz)

        fx = gx - ix0f
        fy = gy - iy0f
        fz = gz - iz0f

        wx = (1.0 - fx, fx)
        wy = (1.0 - fy, fy)
        wz = (1.0 - fz, fz)

        ix0 = ix0f.astype(jnp.int32)
        iy0 = iy0f.astype(jnp.int32)
        iz0 = iz0f.astype(jnp.int32)

        ix = (jnp.mod(ix0, res_i), jnp.mod(ix0 + 1, res_i))
        iy = (jnp.mod(iy0, res_i), jnp.mod(iy0 + 1, res_i))
        iz = (jnp.mod(iz0, res_i), jnp.mod(iz0 + 1, res_i))

        for ax in (0, 1):
            for ay in (0, 1):
                for az in (0, 1):
                    w = wx[ax] * wy[ay] * wz[az] * valid
                    flat_idx = (ix[ax] * res_i + iy[ay]) * res_i + iz[az]
                    plt.atomic_add(out_ref, (flat_idx,), w)

    return kernel


def fused_scatter_raw(positions, res, boxsize, mesh_init=None, block_n=64):
    """Raw (un-normalized) CIC scatter: sum of CIC weights per cell, NO `/rhomean - 1` applied.
    Matches `discodj.core.scatter_and_gather.scatter_or_gather_core`'s own scatter branch before
    the final normalization step.

    :param positions: (n_part, 3) comoving positions
    :param mesh_init: (res, res, res) initial mesh to accumulate onto (default: zeros, matching
        the typical fresh-density-deposit call)
    :return: (res, res, res) raw scattered mesh
    """
    dtype = positions.dtype
    res_i = int(res)
    if mesh_init is None:
        mesh_init = jnp.zeros((res_i, res_i, res_i), dtype=dtype)
    mesh_flat_init = jnp.reshape(mesh_init, (-1,))

    pos_padded, n_part = _pad_particles(positions, block_n)
    n_padded = pos_padded.shape[0]
    valid = jnp.concatenate([jnp.ones((n_part,), dtype=dtype),
                            jnp.zeros((n_padded - n_part,), dtype=dtype)])
    px = pos_padded[:, 0]
    py = pos_padded[:, 1]
    pz = pos_padded[:, 2]
    grid = (n_padded // block_n,)

    kernel = _make_scatter_kernel(res, boxsize)

    out_flat = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=[
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec((block_n,), lambda i: (i,)),
            pl.BlockSpec(memory_space=pl.ANY),
        ],
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((res_i ** 3,), dtype),
        input_output_aliases={4: 0},
        backend="triton",
    )(px, py, pz, valid, mesh_flat_init)

    return jnp.reshape(out_flat, (res_i, res_i, res_i))


def fused_scatter(positions, res, boxsize, n_part_tot, block_n=64):
    """CIC density-contrast scatter (`delta = raw/rhomean - 1`), matching
    `discodj.core.scatter_and_gather.scatter`'s own weight=None convention exactly.
    """
    dtype = positions.dtype
    res_i = int(res)
    raw = fused_scatter_raw(positions, res, boxsize, block_n=block_n)
    rhomean = n_part_tot / res_i ** 3
    return raw / rhomean - 1.0
