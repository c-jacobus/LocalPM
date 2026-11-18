"""Hand-written separable Gaussian-sum convolution kernels (Pallas, Triton backend: A100 = sm_80, where the default Mosaic GPU
backend does not compile) for the open short-range potential of the convf chunk force (2026-10-24; PM_CONVOLUTION_DESIGN.md).

sepconv.conv1d_valid fuses each 1-D pass into one XLA kernel; along the minor axis that is at the bandwidth floor, along the two
major axes it goes through transposed copies (sepconv's own note: "the remaining fix is a hand-written kernel with a fixed layout").
Here a pass is a tiled kernel whose every tap is ONE coalesced masked tile load at an offset along the convolution axis (cached in
L1 / L2), accumulated in registers; the kernel reads from an OFFSET so the crops of the separable chain are free, and the last pass
of each Gaussian ADDS its weighted result into the running potential (no per-Gaussian output array). The minor-axis pass stays XLA's.

    potential(rho_padded, halo, gaussians) == sepconv.synthesize_fine(rho_padded, spec, halo, ("delta",))["delta"]
    up to float32 summation order (gate: investigations/gate_pallas_sr.py).
"""
from __future__ import annotations

from hyppm.settings import ENV  # the engine's settings layer (explicit Config settings -> environment -> default)
import jax
import jax.numpy as jnp
from jax.experimental import pallas as pl
from jax.experimental.pallas import triton as plt

from ...ic import sepconv as sc

# best measured tiles (352^3, f32, A100): axis 1 (1, 16, 64), axis 0 (8, 8, 32)
BLK = {0: (8, 8, 32), 1: (1, 16, 64), 2: (2, 4, 128)}


def _conv_pass1(x, taps, axis, out_shape, off, acc=None, scale=1.0):
    """out[i] = (acc[i] +) scale * sum_t taps[t] x[off + i + t e_axis] for i over out_shape (all axes offset by `off`)."""
    T = len(taps)
    w = [float(v) for v in taps]
    b = BLK[axis]
    M = tuple(int(v) for v in out_shape)
    grid = tuple(-(-M[a] // b[a]) for a in range(3))
    has_acc = acc is not None
    sc_ = float(scale)

    def kernel(*refs):
        x_ref, o_ref = refs[0], refs[-1]
        i = [pl.program_id(a) * b[a] for a in range(3)]
        r = [i[a] + jnp.arange(b[a]) for a in range(3)]
        mo = (r[0][:, None, None] < M[0]) & (r[1][None, :, None] < M[1]) & (r[2][None, None, :] < M[2])
        s = jnp.zeros(b, jnp.float32)
        for t in range(T):
            idx = tuple(pl.ds(i[a] + off[a] + (t if a == axis else 0), b[a]) for a in range(3))
            s = s + w[t] * plt.load(x_ref.at[idx], mask=mo, other=0.0)
        oidx = tuple(pl.ds(i[a], b[a]) for a in range(3))
        if has_acc:
            s = plt.load(refs[1].at[oidx], mask=mo, other=0.0) + sc_ * s
        elif sc_ != 1.0:
            s = sc_ * s
        plt.store(o_ref.at[oidx], s, mask=mo)

    ins = (x, acc) if has_acc else (x,)
    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(M, x.dtype), grid=grid,
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(ins), out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          input_output_aliases=({1: 0} if has_acc else {}), backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=4, num_stages=1))(*ins)


def potential(rhop, halo, gaussians):
    """sum_j c_j N_j (*) rho on the core of a halo-padded rho (rhop: (n + 2 halo)^3). gaussians: [(taps, c_j)]. Per Gaussian: the
    minor-axis (z) pass by XLA (valid), then the y pass by the kernel cropped to the core in y and z, then the x pass by the kernel
    accumulated into the potential."""
    H = int(halo)
    n = tuple(s - 2 * H for s in rhop.shape)
    u = jnp.zeros(n, rhop.dtype)
    for taps, c in gaussians:
        if not c:
            continue
        J = (len(taps) - 1) // 2
        A = sc.conv1d_valid(rhop, taps, 2)                                   # (P, P, P - 2J): z index k <-> padded k + J
        o = H - J
        Bm = conv_pass(A, taps, 1, (n[0] + 2 * J, n[1], n[2]), (o, o, o))    # x keeps a J halo for the last pass
        u = conv_pass(Bm, taps, 0, n, (0, 0, 0), acc=u, scale=c)
    return u


def _conv_same1(x, taps, axis, y=None, beta=0.0, dual=False, scale=1.0):
    """'Same'-size ZERO-PADDED correlation along `axis`, no padded copy: out[i] = scale * sum_t taps[t] x[i + t - R] (R = (T-1)/2,
    reads outside the array are 0) (2026-11-04, the pyramid short range and its adjoint).
      dual=False: returns scale * conv + beta * y            (y optional: an addend fused into the same pass)
      dual=True:  returns (conv, y + beta * conv)             (the cascade's state AND the running potential, one read of x)
    float32. Symmetric taps (Gaussians) make this its own transpose.
    NO NEGATIVE LOAD STARTS (2026-11-04): a masked Triton load whose block starts before the array faults (CUDA_ERROR_ILLEGAL_ADDRESS)
    once the operand exceeds ~2^30 elements (measured: offset -1 faults at 1232^3, +1 does not; 1024^3 is fine either way). The kernel
    therefore computes rows R..n of the convolved axis only (every load starts at >= 0) and the first R rows -- a thin slab -- come
    from XLA, written in place (dynamic_update_slice), with no slabbed concatenation and no extra full-size copy."""
    T = len(taps)
    R = (T - 1) // 2
    w = [float(v) for v in taps]
    b = BLK[axis]
    M = tuple(int(v) for v in x.shape)
    row0 = [R if a == axis else 0 for a in range(3)]
    grid = tuple(max(1, -(-(M[a] - row0[a]) // b[a])) for a in range(3))
    has_y = y is not None
    be, sc_ = float(beta), float(scale)

    def kernel(*refs):
        x_ref = refs[0]
        i = [row0[a] + pl.program_id(a) * b[a] for a in range(3)]
        r = [i[a] + jnp.arange(b[a]) for a in range(3)]
        mo = (r[0][:, None, None] < M[0]) & (r[1][None, :, None] < M[1]) & (r[2][None, None, :] < M[2])
        ra = [r[0][:, None, None], r[1][None, :, None], r[2][None, None, :]][axis]
        s = jnp.zeros(b, jnp.float32)
        for t in range(T):
            o = t - R
            m = mo & (ra + o < M[axis])
            idx = tuple(pl.ds(i[a] + (o if a == axis else 0), b[a]) for a in range(3))
            s = s + w[t] * plt.load(x_ref.at[idx], mask=m, other=0.0)
        oidx = tuple(pl.ds(i[a], b[a]) for a in range(3))
        if dual:
            v_ref, u_ref = refs[-2], refs[-1]
            plt.store(v_ref.at[oidx], s, mask=mo)
            u = plt.load(refs[1].at[oidx], mask=mo, other=0.0) + be * s if has_y else be * s
            plt.store(u_ref.at[oidx], u, mask=mo)
        else:
            o_ref = refs[-1]
            if sc_ != 1.0:
                s = sc_ * s
            if has_y:
                s = s + be * plt.load(refs[1].at[oidx], mask=mo, other=0.0)
            plt.store(o_ref.at[oidx], s, mask=mo)

    ins = (x, y) if has_y else (x,)
    shp = jax.ShapeDtypeStruct(M, x.dtype)
    outs = (shp, shp) if dual else shp
    ospec = (pl.BlockSpec(memory_space=pl.ANY),) * 2 if dual else pl.BlockSpec(memory_space=pl.ANY)
    alias = ({1: 1} if (dual and has_y) else {})
    res = pl.pallas_call(kernel, out_shape=outs, grid=grid, in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * len(ins),
                         out_specs=ospec, input_output_aliases=alias, backend="triton",
                         compiler_params=plt.CompilerParams(num_warps=4, num_stages=1))(*ins)
    if R == 0:
        return res
    # the first R rows along the axis: x[0:2R] with R zeros in front, a VALID correlation (sepconv's conv1d_valid is a convolution:
    # reversed taps), written in place
    xs = jax.lax.slice_in_dim(x, 0, min(2 * R, M[axis]), axis=axis)
    pad = [(0, 0)] * 3
    pad[axis] = (R, max(0, 2 * R - M[axis]))
    head = sc.conv1d_valid(jnp.pad(xs, pad), tuple(w[::-1]), axis)
    if dual:
        v, u = res
        uh = (jax.lax.slice_in_dim(y, 0, R, axis=axis) + be * head) if has_y else be * head
        return (jax.lax.dynamic_update_slice_in_dim(v, head.astype(v.dtype), 0, axis),
                jax.lax.dynamic_update_slice_in_dim(u, uh.astype(u.dtype), 0, axis))
    hh = sc_ * head
    if has_y:
        hh = hh + be * jax.lax.slice_in_dim(y, 0, R, axis=axis)
    return jax.lax.dynamic_update_slice_in_dim(res, hh.astype(res.dtype), 0, axis)


# ----------------------------------------------------------------------------- large arrays (2026-11-04)
# The Triton kernels fault (CUDA_ERROR_ILLEGAL_ADDRESS) once an operand exceeds 2^30 float32 elements (4 GiB: measured, 1024^3 runs,
# 1100^3 faults) -- the C = 512 chunk's 2x mesh is 1184^3 (1232^3 padded). Above SLAB_MAX elements the passes run on slabs along axis 0
# (with the R-row halo when the pass is along axis 0; the global edges keep their zero padding), each launch addressing < 2 GiB.
SLAB_MAX = 1 << 29
# 2026-11-04 (memory audit): the fault was the NEGATIVE-start masked loads only (see _conv_same1); with those removed the passes run
# unslabbed at 1232^3 and the slab-concatenate copy (one full extra field per pass) is gone. PALLAS_SLAB=1 restores the slabbed path.
import os as _os
SLAB = ENV.get("PALLAS_SLAB", "0") == "1"


def _bounds(n0, plane):
    ns = -(-n0 * plane // SLAB_MAX)
    step = -(-n0 // ns)
    return [(a, min(a + step, n0)) for a in range(0, n0, step)]


def conv_same(x, taps, axis, y=None, beta=0.0, dual=False, scale=1.0):
    """'Same'-size ZERO-PADDED correlation along `axis` (see _conv_same1), slabbed above SLAB_MAX elements."""
    if x.size <= SLAB_MAX or not SLAB:
        return _conv_same1(x, taps, axis, y=y, beta=beta, dual=dual, scale=scale)
    R = (len(taps) - 1) // 2
    n0 = x.shape[0]
    vs, us = [], []
    for a, b in _bounds(n0, x.size // n0):
        if axis == 0:
            lo, hi = max(a - R, 0), min(b + R, n0)
            v = _conv_same1(x[lo:hi], taps, 0, scale=scale)[a - lo:a - lo + (b - a)]
            if dual:
                vs.append(v); us.append((y[a:b] + beta * v) if y is not None else beta * v)
            else:
                vs.append(v if y is None else v + beta * y[a:b])
        else:
            r = _conv_same1(x[a:b], taps, axis, y=None if y is None else y[a:b], beta=beta, dual=dual, scale=scale)
            if dual:
                vs.append(r[0]); us.append(r[1])
            else:
                vs.append(r)
    if dual:
        return jnp.concatenate(vs, 0), jnp.concatenate(us, 0)
    return jnp.concatenate(vs, 0)


def conv_pass(x, taps, axis, out_shape, off, acc=None, scale=1.0):
    """VALID correlation read at an offset (see _conv_pass1), slabbed along axis 0 when an operand exceeds SLAB_MAX elements."""
    M = tuple(int(v) for v in out_shape)
    if (x.size <= SLAB_MAX and M[0] * M[1] * M[2] <= SLAB_MAX) or not SLAB:
        return _conv_pass1(x, taps, axis, M, off, acc=acc, scale=scale)
    T = len(taps)
    outs = []
    for a, b in _bounds(M[0], max(x.size // x.shape[0], M[1] * M[2])):
        lo = off[0] + a
        hi = off[0] + b + (T - 1 if axis == 0 else 0)
        outs.append(_conv_pass1(x[lo:hi], taps, axis, (b - a, M[1], M[2]), (0, off[1], off[2]),
                                acc=None if acc is None else acc[a:b], scale=scale))
    return jnp.concatenate(outs, 0)


def _acc_kernel(x, taps, axis, acc, out_off, I_lo, I_hi, shift):
    """acc[out_off + I] += sum_t taps[t] x[I + shift - t] along `axis` for I in [I_lo, I_hi) (and [0, n_b) on the other axes), in place
    (input_output_aliases). Callers guarantee I_lo + shift - (T - 1) >= 0: no negative load starts."""
    T = len(taps)
    w = [float(v) for v in taps]
    b = BLK[axis]
    N = tuple(int(v) for v in x.shape)
    E = [N[a] if a != axis else I_hi for a in range(3)]
    row0 = [I_lo if a == axis else 0 for a in range(3)]
    grid = tuple(max(1, -(-(E[a] - row0[a]) // b[a])) for a in range(3))
    off = tuple(int(v) for v in out_off)

    def kernel(x_ref, acc_ref, o_ref):
        i = [row0[a] + pl.program_id(a) * b[a] for a in range(3)]
        r = [i[a] + jnp.arange(b[a]) for a in range(3)]
        mo = (r[0][:, None, None] < E[0]) & (r[1][None, :, None] < E[1]) & (r[2][None, None, :] < E[2])
        ra = [r[0][:, None, None], r[1][None, :, None], r[2][None, None, :]][axis]
        s_ = jnp.zeros(b, jnp.float32)
        for t in range(T):
            m = mo & (ra + shift - t < N[axis])
            idx = tuple(pl.ds(i[a] + ((shift - t) if a == axis else 0), b[a]) for a in range(3))
            s_ = s_ + w[t] * plt.load(x_ref.at[idx], mask=m, other=0.0)
        oidx = tuple(pl.ds(off[a] + i[a], b[a]) for a in range(3))
        plt.store(o_ref.at[oidx], plt.load(acc_ref.at[oidx], mask=mo, other=0.0) + s_, mask=mo)

    return pl.pallas_call(kernel, out_shape=jax.ShapeDtypeStruct(acc.shape, acc.dtype), grid=grid,
                          in_specs=[pl.BlockSpec(memory_space=pl.ANY)] * 2, out_specs=pl.BlockSpec(memory_space=pl.ANY),
                          input_output_aliases={1: 0}, backend="triton",
                          compiler_params=plt.CompilerParams(num_warps=4, num_stages=1))(x, acc)


def conv_acc_into(x, taps, axis, acc, out_off):
    """acc[out_off + I] += sum_t taps[t] x[I - t] along `axis`, for I in [0, n_a + T - 1) along the axis and [0, n_b) on the others
    (the FULL correlation of x placed into a larger accumulator at an offset: the transpose of a VALID derivative pass), acc updated
    IN PLACE -- no padded copy of x, no full-size temporary (2026-11-04, memory audit (a)). No negative load starts (the > 2^30-element
    fault): the bulk I >= T - 1 reads x directly; the head I < T - 1 reads a THIN front-padded copy of x's first T - 1 rows. Both are
    in-place kernel calls (a dynamic_update_slice of the head made XLA copy the whole accumulator: +7 GiB at 1232^3)."""
    T = len(taps)
    H = T - 1
    N = x.shape[axis]
    acc = _acc_kernel(x, taps, axis, acc, out_off, H, N + H, 0)
    xs = jax.lax.slice_in_dim(x, 0, min(H, N), axis=axis)
    pad = [(0, 0)] * 3
    pad[axis] = (H, 0)
    return _acc_kernel(jnp.pad(xs, pad), taps, axis, acc, out_off, 0, H, H)
