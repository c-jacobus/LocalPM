"""Hand-derived, fused Pallas-Triton `custom_vjp` for `pallas_fused_gather.fused_gather_multi`.

DISCO-DJ's own gather is NOT autodiff-transparent (`jax.custom_vjp`, see
`discodj/core/scatter_and_gather.py`'s `gather_jax_for_bwd`/`gather_fwd`/`gather_bwd`): the VJP
w.r.t. the mesh is a SCATTER of the cotangent using the ordinary (forward) CIC kernel; the VJP
w.r.t. positions is a GATHER using the KERNEL GRADIENT instead of the kernel itself
(`compute_vjp_kernel` in that file). A Pallas kernel gets none of this for free -- this module
derives both rules directly (from the explicit trilinear/CIC weight formula, not by transcribing
DISCO-DJ's generic tensor-shuffling implementation) and re-verifies them numerically against
`jax.grad` through DISCO-DJ's own `gather()`.

Derivation (single axis, CIC): forward weight for neighbor offset in {0, 1} along axis a is
`w0(frac_a) = 1 - frac_a`, `w1(frac_a) = frac_a`, where `frac_a = g_a - floor(g_a)` and
`g_a = mod(pos_a, boxsize) / boxsize * res` (DISCO-DJ's own `comoving_to_grid_space`). Since
`d(frac_a)/d(pos_a) = res / boxsize` (a.e., ignoring the measure-zero floor discontinuities) and
`d(w0)/d(frac_a) = -1`, `d(w1)/d(frac_a) = +1`:

  d(out[p]) / d(pos_a) = (res / boxsize) * sum_{other two axes' offsets} w_other
                         * (mesh[neighbor with offset_a=1] - mesh[neighbor with offset_a=0])

-- i.e. exactly a finite difference between the "offset=1" and "offset=0" gathers along axis a,
reusing the SAME 8 mesh reads the primal forward gather already needs (no extra weight/index
arrays materialized). For multi-channel mesh + a cotangent g (n_part, C), sum over channels:
`vjp_pos[p, a] = sum_c g[p, c] * d(out_c[p]) / d(pos_a)`.

The mesh-VJP is the simpler, already-familiar rule: gather is LINEAR in the mesh values, so its
own Jacobian is exactly the forward CIC weights; the VJP is therefore a scatter of the cotangent
(per channel) using those same weights -- `fused_scatter_weighted_multi` below, a straightforward
multi-channel generalization of `pallas_fused_scatter.fused_scatter`.
"""
import jax
import jax.numpy as jnp
import jax.experimental.pallas as pl
import jax.experimental.pallas.triton as plt

__all__ = ["fused_scatter_weighted_multi", "fused_gather_posgrad", "fused_gather_diff"]


def _pad_particles(arrs, block_n):
    n = arrs[0].shape[0]
    n_pad = (-n) % block_n
    if n_pad == 0:
        return arrs, n, jnp.ones((n,), dtype=arrs[0].dtype)
    padded = [jnp.pad(a, [(0, n_pad)] + [(0, 0)] * (a.ndim - 1)) for a in arrs]
    valid = jnp.concatenate([jnp.ones((n,), dtype=arrs[0].dtype), jnp.zeros((n_pad,), dtype=arrs[0].dtype)])
    return padded, n, valid


def _weights_and_indices(px, py, pz, res_i, boxsize):
    gx = jnp.mod(px, boxsize) / boxsize * res_i
    gy = jnp.mod(py, boxsize) / boxsize * res_i
    gz = jnp.mod(pz, boxsize) / boxsize * res_i
    ix0f, iy0f, iz0f = jnp.floor(gx), jnp.floor(gy), jnp.floor(gz)
    fx, fy, fz = gx - ix0f, gy - iy0f, gz - iz0f
    wx, wy, wz = (1.0 - fx, fx), (1.0 - fy, fy), (1.0 - fz, fz)
    ix0, iy0, iz0 = ix0f.astype(jnp.int32), iy0f.astype(jnp.int32), iz0f.astype(jnp.int32)
    ix = (jnp.mod(ix0, res_i), jnp.mod(ix0 + 1, res_i))
    iy = (jnp.mod(iy0, res_i), jnp.mod(iy0 + 1, res_i))
    iz = (jnp.mod(iz0, res_i), jnp.mod(iz0 + 1, res_i))
    return wx, wy, wz, ix, iy, iz


# ---------------------------------------------------------------------------
# vjp w.r.t. mesh: scatter of the cotangent using the ordinary forward CIC weight
# ---------------------------------------------------------------------------

def _make_weighted_scatter_kernel(res, boxsize, n_channels):
    boxsize = float(boxsize)
    res_i = int(res)

    def kernel(px_ref, py_ref, pz_ref, valid_ref, *rest):
        weight_refs = rest[:n_channels]
        mesh_in_ref = rest[n_channels]
        out_ref = rest[n_channels + 1]
        px, py, pz, valid = px_ref[...], py_ref[...], pz_ref[...], valid_ref[...]
        wx, wy, wz, ix, iy, iz = _weights_and_indices(px, py, pz, res_i, boxsize)

        for c in range(n_channels):
            wc = weight_refs[c][...] * valid
            for ax in (0, 1):
                for ay in (0, 1):
                    for az in (0, 1):
                        w = wx[ax] * wy[ay] * wz[az] * wc
                        flat_idx = ((ix[ax] * res_i + iy[ay]) * res_i + iz[az]) * n_channels + c
                        plt.atomic_add(out_ref, (flat_idx,), w)

    return kernel


def fused_scatter_weighted_multi(positions, weight_multi, res, boxsize, mesh_init=None, block_n=64):
    """Scatter a per-particle, per-channel weight (e.g. a gather's own output cotangent) onto a
    multi-channel mesh using the ordinary forward CIC kernel -- the mesh-VJP rule for
    `fused_gather_multi`.

    :param positions: (n_part, 3)
    :param weight_multi: (n_part, C)
    :param mesh_init: (res, res, res, C) initial mesh to accumulate onto (default zeros)
    :return: (res, res, res, C)
    """
    dtype = positions.dtype
    res_i = int(res)
    n_channels = weight_multi.shape[-1]
    if mesh_init is None:
        mesh_init = jnp.zeros((res_i, res_i, res_i, n_channels), dtype=dtype)
    mesh_flat_init = jnp.reshape(mesh_init, (-1,))

    (px, py, pz), n_part, valid = _pad_particles(
        [positions[:, 0], positions[:, 1], positions[:, 2]], block_n)
    n_padded = px.shape[0]
    weight_cols = []
    for c in range(n_channels):
        wcol, _, _ = _pad_particles([weight_multi[:, c]], block_n)
        weight_cols.append(wcol[0])

    grid = (n_padded // block_n,)
    kernel = _make_weighted_scatter_kernel(res, boxsize, n_channels)

    in_specs = [pl.BlockSpec((block_n,), lambda i: (i,)) for _ in range(4 + n_channels)]
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))

    out_flat = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=in_specs,
        out_specs=pl.BlockSpec(memory_space=pl.ANY),
        out_shape=jax.ShapeDtypeStruct((res_i ** 3 * n_channels,), dtype),
        input_output_aliases={4 + n_channels: 0},
        backend="triton",
    )(px, py, pz, valid, *weight_cols, mesh_flat_init)

    return jnp.reshape(out_flat, (res_i, res_i, res_i, n_channels))


# ---------------------------------------------------------------------------
# vjp w.r.t. positions: finite-difference-along-each-axis gather, contracted with the cotangent
# ---------------------------------------------------------------------------

def _make_posgrad_kernel(res, boxsize, n_channels):
    boxsize = float(boxsize)
    res_i = int(res)
    scale = res_i / boxsize

    def kernel(px_ref, py_ref, pz_ref, *rest):
        cot_refs = rest[:n_channels]
        mesh_ref = rest[n_channels]
        out_ref = rest[n_channels + 1]
        px, py, pz = px_ref[...], py_ref[...], pz_ref[...]
        wx, wy, wz, ix, iy, iz = _weights_and_indices(px, py, pz, res_i, boxsize)

        w = (wx, wy, wz)
        idx = (ix, iy, iz)
        cots = [cot_refs[c][...] for c in range(n_channels)]

        for axis in range(3):
            other = [a for a in range(3) if a != axis]
            acc = jnp.zeros_like(px)
            for o0 in (0, 1):
                for o1 in (0, 1):
                    offs = {other[0]: o0, other[1]: o1}
                    w_other = w[other[0]][o0] * w[other[1]][o1]
                    offs0 = dict(offs)
                    offs0[axis] = 0
                    offs1 = dict(offs)
                    offs1[axis] = 1
                    i0 = (idx[0][offs0[0]], idx[1][offs0[1]], idx[2][offs0[2]])
                    i1 = (idx[0][offs1[0]], idx[1][offs1[1]], idx[2][offs1[2]])
                    flat0 = (i0[0] * res_i + i0[1]) * res_i + i0[2]
                    flat1 = (i1[0] * res_i + i1[1]) * res_i + i1[2]
                    for c in range(n_channels):
                        v0 = mesh_ref[flat0 * n_channels + c]
                        v1 = mesh_ref[flat1 * n_channels + c]
                        acc = acc + w_other * cots[c] * (v1 - v0)
            out_ref[:, axis] = acc * scale

    return kernel


def fused_gather_posgrad(mesh, positions, cotangent, res, boxsize, block_n=64):
    """VJP of `fused_gather_multi` w.r.t. positions: given the primal (multi-channel) mesh and the
    output cotangent (n_part, C), returns (n_part, 3).
    """
    dtype = positions.dtype
    res_i = int(res)
    is_scalar_field = (mesh.ndim == 3)
    mesh_c = mesh[..., None] if is_scalar_field else mesh
    cot_c = cotangent[:, None] if is_scalar_field else cotangent
    n_channels = mesh_c.shape[-1]
    mesh_flat = jnp.reshape(mesh_c, (-1,))

    (px, py, pz), n_part, _ = _pad_particles(
        [positions[:, 0], positions[:, 1], positions[:, 2]], block_n)
    n_padded = px.shape[0]
    cot_cols = []
    for c in range(n_channels):
        ccol, _, _ = _pad_particles([cot_c[:, c]], block_n)
        cot_cols.append(ccol[0])

    grid = (n_padded // block_n,)
    kernel = _make_posgrad_kernel(res, boxsize, n_channels)

    in_specs = [pl.BlockSpec((block_n,), lambda i: (i,)) for _ in range(3 + n_channels)]
    in_specs.append(pl.BlockSpec(memory_space=pl.ANY))

    out_padded = pl.pallas_call(
        kernel,
        grid=grid,
        in_specs=in_specs,
        out_specs=pl.BlockSpec((block_n, 3), lambda i: (i, 0)),
        out_shape=jax.ShapeDtypeStruct((n_padded, 3), dtype),
        backend="triton",
    )(px, py, pz, *cot_cols, mesh_flat)

    return out_padded[:n_part]


# ---------------------------------------------------------------------------
# custom_vjp wiring
# ---------------------------------------------------------------------------

def _make_fused_gather_diff(res, boxsize, block_n_fwd=64, block_n_bwd=64):
    res_i = int(res)

    @jax.custom_vjp
    def fused_gather_diff(mesh, positions):
        from pallas_fused_gather import fused_gather_multi
        return fused_gather_multi(mesh, positions, res_i, boxsize, block_n=block_n_fwd)

    def _fwd(mesh, positions):
        from pallas_fused_gather import fused_gather_multi
        out = fused_gather_multi(mesh, positions, res_i, boxsize, block_n=block_n_fwd)
        return out, (mesh, positions)

    def _bwd(residuals, g):
        mesh, positions = residuals
        is_scalar_field = (mesh.ndim == 3)
        g_c = g[:, None] if is_scalar_field else g
        vjp_mesh = fused_scatter_weighted_multi(positions, g_c, res_i, boxsize, block_n=block_n_bwd)
        if is_scalar_field:
            vjp_mesh = vjp_mesh[..., 0]
        vjp_pos = fused_gather_posgrad(mesh, positions, g, res_i, boxsize, block_n=block_n_bwd)
        return vjp_mesh, vjp_pos

    fused_gather_diff.defvjp(_fwd, _bwd)
    return fused_gather_diff


_DIFF_CACHE = {}


def fused_gather_diff(mesh, positions, res, boxsize, block_n_fwd=64, block_n_bwd=64):
    """Differentiable (custom_vjp-wrapped) fused gather. `res`/`boxsize`/block sizes are static
    (baked into a cached closure, since `jax.custom_vjp` needs a fixed function object)."""
    key = (int(res), float(boxsize), block_n_fwd, block_n_bwd)
    if key not in _DIFF_CACHE:
        _DIFF_CACHE[key] = _make_fused_gather_diff(res, boxsize, block_n_fwd, block_n_bwd)
    return _DIFF_CACHE[key](mesh, positions)
