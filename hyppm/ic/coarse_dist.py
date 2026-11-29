"""The FFT-free IC's GLOBAL coarse stages split over EVERY GPU of the job (2026-11-18, multi-node production work).

Before: every rank evaluated the whole global coarse operator itself (`multilevel.apply_coarse_shared` + the BAO level's kernels; split over
its own 4 GPUs at most, `make_coarse_split`), so its cost grew with the WHOLE volume and was paid once per rank: in the 25-rank 5 x 5 x 1 Gpc/h
block-frame layer (2026-11-14) ic.coarse1 + ic.coarse2 were 14 s of a 32 s forward and their adjoints 21 s of a 38 s gradient, against
~0.3 s on one tile alone.

Here the operator is written as a SUM OF INDEPENDENT PIECES, and the pieces are dealt out over all global devices:
  * the multigrid pole solves (`multilevel.mg_apply`, one per pole; padded with zero-residue copies of pole 0, which add exactly 0);
  * every compact kernel (the coarse K_B of each output, the BAO level's kernels) applied in x-SLABS (the Tucker 1-D-pass form of
    `multilevel.conv_kernel_tucker_slabbed`: each slab is a valid convolution on its own periodic halo, so a slab's rows are exact);
  * the mean ("dc") term, on device 0.
Every device computes its share into a full-size zero array; the shares are summed over each process's devices and then across processes
(dist.allreduce), and every rank holds the result on its first local device. The adjoint is the VJP of the same per-device map (linear), psum'd. Values equal the single-device
operator up to the summation order (float64: ~1e-15).

    op = make(outputs, poles, n_cycles, h_lo, lap_taps, kernel_rank)
        outputs: list per output of dict(res=residues (P,) or None, dc=float, kernels=[radial kernel arrays (odd cube)],
                                         raw_kernels=[kernels applied to x itself, NOT mean-removed (the BAO level's convention)])
    fwd(x) -> tuple of outputs (on the rank's first device);  bwd(x, cts) -> d<cts, fwd(x)>/dx (same place)

The input must be IDENTICAL on every rank (the IC's coarse noise sums are allreduced before this stage). With one process and one device the
same code runs as a plain function (the regression gate: `tests/diffpm/coarse_dist_check.py`).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import multilevel as ml

_TF = {}


def _factors(kern, R):
    key = (id(kern), R)
    if key not in _TF:
        _TF[key] = (kern, ml.tucker_factors(kern, R))          # keep kern alive: id() must stay unique
    return _TF[key][1]


def _slab_conv(xp, fac, Rmax, i0, sw, dtype):
    """rows [i0, i0 + sw) of the periodic convolution of x with the Tucker kernel `fac`; xp = x with an Rmax-row periodic halo on axis 0."""
    Ux, Uy, Uz, core = (jnp.asarray(a, dtype) for a in fac)
    Rc = (Ux.shape[0] - 1) // 2
    R = core.shape[0]
    xs = jax.lax.dynamic_slice_in_dim(xp, i0 + Rmax - Rc, sw + 2 * Rc, axis=0)

    def body(c, acc):
        tz = ml._conv1d_arr(xs, Uz[:, c], 2)
        Ty = jax.vmap(lambda t: ml._conv1d_arr(tz, t, 1))(Uy.T)
        return acc + jnp.einsum("ab,bxyz->axyz", core[:, :, c], Ty, precision=jax.lax.Precision.HIGHEST)
    acc = jax.lax.fori_loop(0, R, body, jnp.zeros((R,) + xs.shape, dtype))
    out = 0.0
    for jj in range(-Rc, Rc + 1):
        out = out + jnp.einsum("a,axyz->xyz", Ux[jj + Rc], jax.lax.slice_in_dim(acc, Rc - jj, Rc - jj + sw, axis=1),
                               precision=jax.lax.Precision.HIGHEST)
    return out


def _slab_width(n0, ndev):
    """the largest divisor of n0 that is <= 64 and still gives every device a slab when possible (>= 8 rows)."""
    divs = [d for d in range(1, min(n0, 64) + 1) if n0 % d == 0]
    good = [d for d in divs if n0 // d >= ndev and d >= 8]
    return max(good) if good else max(divs)


def make(outputs, poles, n_cycles, h_lo, lap_taps, kernel_rank=12, devices=None):
    """see the module docstring. devices: None = every global device (one pmap over the job); a list = those (single process only)."""
    from hyppm.lightcone import dist as _DI0
    # processes and this process's index from dist (jax.distributed or LH_TRANSPORT=mpi, where JAX sees only its own devices)
    multi = _DI0.NPROC > 1
    devs = jax.local_devices() if (devices is None and _DI0.MPI_ON) else (jax.devices() if devices is None else list(devices))
    assert not (multi and devices is not None), "multi-process: the split runs over every global device"
    nd = len(devs) * (_DI0.NPROC if _DI0.MPI_ON else 1)       # equal local device counts per process
    nout = len(outputs)
    P = len(poles)
    per = -(-P // nd) if P else 0
    pol = onp.zeros(nd * per)
    res = onp.zeros((nout, nd * per))
    if P:
        pol[:P] = onp.asarray(poles)
        pol[P:] = pol[0]
        for i, o in enumerate(outputs):
            if o.get("res") is not None:
                res[i, :P] = onp.asarray(o["res"])
    facs = [[_factors(k, kernel_rank) for k in o.get("kernels", [])] for o in outputs]
    rfacs = [[_factors(k, kernel_rank) for k in o.get("raw_kernels", [])] for o in outputs]
    dcs = onp.asarray([float(o.get("dc", 0.0)) for o in outputs])
    Rmax = max([(f[0].shape[0] - 1) // 2 for fs in facs + rfacs for f in fs] + [0])
    lap = onp.asarray(lap_taps)

    def per_device(x, gi):
        """this device's share of every output, full size. gi: the device's index in the job (traced)."""
        dt = x.dtype
        n0 = x.shape[0]
        m0 = jnp.mean(x)
        xc = x - m0
        outs = [jnp.where(gi == 0, jnp.asarray(dcs[i], dt) * m0, jnp.zeros((), dt)) * jnp.ones(x.shape, dt) for i in range(nout)]
        if P:
            b = jax.lax.dynamic_slice_in_dim(jnp.asarray(pol, dt), gi * per, per)
            sols = jax.vmap(lambda bj: ml.mg_apply(xc, bj, h_lo, lap, n_cycles))(b)
            for i in range(nout):
                a = jax.lax.dynamic_slice_in_dim(jnp.asarray(res[i], dt), gi * per, per)
                outs[i] = outs[i] + jnp.tensordot(a, sols, axes=1, precision=jax.lax.Precision.HIGHEST)
        if Rmax:
            sw = _slab_width(n0, nd)
            ns = n0 // sw
            nper = -(-ns // nd)
            xp = jnp.concatenate([xc[n0 - Rmax:], xc, xc[:Rmax]], axis=0)
            xr = jnp.concatenate([x[n0 - Rmax:], x, x[:Rmax]], axis=0) if any(rfacs) else None

            def one(k, outs_):
                s = gi * nper + k
                w = (s < ns).astype(dt)
                i0 = jnp.minimum(s, ns - 1) * sw
                new = []
                for i in range(nout):
                    if not facs[i] and not rfacs[i]:
                        new.append(outs_[i]); continue
                    v = sum([_slab_conv(xp, f, Rmax, i0, sw, dt) for f in facs[i]] + [_slab_conv(xr, f, Rmax, i0, sw, dt) for f in rfacs[i]])
                    cur = jax.lax.dynamic_slice_in_dim(outs_[i], i0, sw, axis=0)
                    new.append(jax.lax.dynamic_update_slice_in_dim(outs_[i], cur + w * v, i0, axis=0))
                return tuple(new)
            outs = list(jax.lax.fori_loop(0, nper, one, tuple(outs)))
        return jnp.stack(outs)

    if nd == 1:                                               # one device: the plain function
        d0 = devs[0]
        f1 = jax.jit(lambda x: per_device(x, jnp.int32(0)))
        b1 = jax.jit(lambda x, ct: jax.vjp(lambda y: per_device(y, jnp.int32(0)), x)[1](ct)[0])

        def fwd(x):
            r = f1(jax.device_put(x, d0))
            return tuple(r[i] for i in range(nout))

        def bwd(x, cts):
            x = jax.device_put(x, d0)
            return b1(x, jnp.stack([jax.device_put(c, d0) for c in cts]))
        return fwd, bwd

    # several devices: a pmap over THIS process's devices only, each computing its share by its index in the job (passed as data), the shares
    # summed on the first local device, then across processes by dist.allreduce (host-staged NCCL psum). Only proven collective patterns:
    # ONE compiled pmap spanning many processes (psum inside it) crashed with 8 one-GPU processes (std::bad_alloc + segfaults, gate
    # 61569177 / 61570782; 2 processes x 4 GPUs passed). Cross-process data = one coarse field per output (64 MB on the 4 x 4 x 0.5 Gpc/h
    # MAP, 400 MB on the 5 x 5 x 1 layer).
    from hyppm.lightcone import dist as _DI
    loc = jax.local_devices() if multi else devs
    nloc = len(loc)
    base = _DI.RANK * nloc if multi else 0                     # equal local device counts per process (every launcher here)
    gis = onp.arange(base, base + nloc, dtype=onp.int32)
    d0 = loc[0]
    pf = jax.pmap(lambda x, gi: per_device(x, gi), devices=loc)
    pb = jax.pmap(lambda x, ct, gi: jax.vjp(lambda y: per_device(y, gi), x)[1](ct)[0], devices=loc)
    add = jax.jit(lambda *a: sum(a))

    def rep(a):
        return jax.device_put_replicated(jax.device_put(jnp.asarray(a), d0), loc)

    def total(r):
        parts = [jax.device_put(s_.data.reshape(r.shape[1:]), d0) for s_ in r.addressable_shards]
        t = add(*parts) if len(parts) > 1 else parts[0]
        if multi:
            t = jax.device_put(jnp.asarray(_DI.allreduce(onp.asarray(t))), d0)
        return t

    def fwd(x):
        r = total(pf(rep(x), gis))
        return tuple(r[i] for i in range(nout))

    def bwd(x, cts):
        ct = jnp.stack([jax.device_put(c, d0) for c in cts])
        return total(pb(rep(x), rep(ct), gis))
    return fwd, bwd


def from_specs(specs, n_cycles, kernel_rank=12, extra_kernels=None, devices=None):
    """make() for CoarseSpecs that share their poles (cd / cp, or c2 alone); extra_kernels[i]: further radial kernels added to output i,
    applied to the RAW input (the BAO level's, on the same grid at 512 per Gpc/h: coarse1 = cdcp(g) + bao(g))."""
    s0 = specs[0]
    for s_ in specs[1:]:
        assert (onp.array_equal(onp.asarray(s_.poles), onp.asarray(s0.poles)) and s_.h_lo == s0.h_lo
                and onp.array_equal(onp.asarray(s_.lap_taps), onp.asarray(s0.lap_taps))), "specs must share poles"
    outs = [dict(res=onp.asarray(s_.residues), dc=float(getattr(s_, "dc", 0.0)),
                 kernels=[s_.kernel], raw_kernels=list((extra_kernels or [[]] * len(specs))[i])) for i, s_ in enumerate(specs)]
    return make(outs, onp.asarray(s0.poles), n_cycles, s0.h_lo, s0.lap_taps, kernel_rank, devices)


def kernels_only(kernels_per_output, kernel_rank=12, devices=None):
    """make() for outputs that are sums of radial kernels only (the BAO level on its own grid at 256 / 128 per Gpc/h)."""
    outs = [dict(res=None, dc=0.0, raw_kernels=list(ks)) for ks in kernels_per_output]
    return make(outs, onp.zeros(0), 0, 1.0, onp.zeros(3), kernel_rank, devices)
