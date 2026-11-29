"""Slab-sharded fine-grid state for the chunked lightcone inference (LH_SHARD=1).

Each rank OWNS an x-slab of the global fine grid made of whole chunk columns, so every chunk it evolves has
its core inside the slab. Everything the model reads through windows (the noise, the likelihood cotangent)
is first extended by a halo of H cells from the two x-neighbours (`pre`); everything it deposits through
windows (galaxy / matter fields, the IC gradient) is accumulated on the extended slab and folded back onto
the owners (`post`, the exact adjoint of `pre`). With one rank the halo wraps periodically onto the rank's
own slab, so the frame reproduces the global model exactly -- the regression gate.

Above the model, global FFTs are slab -> pencil: rfft over z, fft over y on the x-slab, an all_to_all
(split y, concatenate x) and an fft over x; the spectrum is sharded in k_y. Collectives run on one GPU per
process (a pmap over the processes' first devices: ppermute / all_to_all over NCCL).
"""
import numpy as onp
import jax
import jax.numpy as jnp

from hyppm.lightcone import dist as DI


def _proc_devices():
    """the first local device of every process, in process order."""
    devs = {}
    for d in jax.devices():
        if d.process_index not in devs or d.id < devs[d.process_index].id:
            devs[d.process_index] = d
    return [devs[p] for p in sorted(devs)]


class GlobalFrame:
    """the whole periodic box in one array (single process, or LH_DIST round-robin)."""
    sharded = False

    def __init__(self, shape):
        self.shape = self.lshape = tuple(shape)
        self.x0, self.nx, self.H = 0, shape[0], 0

    def ravel(self, lo, n):
        idx = [(lo[a] + onp.arange(n)) % self.shape[a] for a in range(3)]
        return onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), self.shape).reshape(-1).astype(onp.int64)

    def axes(self, lo, n):
        """the window's PER-AXIS indices (3, n) int32 (a window is a periodic box: 3 n ints, not n^3)."""
        return onp.stack([(lo[a] + onp.arange(n)) % self.shape[a] for a in range(3)]).astype(onp.int32)

    def pre(self, x):
        return x

    def post(self, x):
        return x


class SlabFrame:
    """rank's x-slab [x0, x0 + nx) of whole chunk columns, extended by H halo cells on each side."""
    sharded = True

    def __init__(self, shape, x0, nx, H):
        self.shape = tuple(shape)
        self.x0, self.nx, self.H = x0, nx, H
        self.lshape = (nx + 2 * H,) + self.shape[1:]
        self.y0, self.oshape = 0, (nx,) + self.shape[1:]
        assert H <= nx, "the halo must come from the nearest neighbours only"
        self._pd = _proc_devices() if DI.NPROC > 1 and not DI.MPI_ON else None
        self._perm = None

    def owns(self, c, C):
        """chunk c (chunk coordinates, core size C) has its core in this rank's owned block."""
        return self.x0 <= c[0] * C < self.x0 + self.nx

    def ravel(self, lo, n):
        """flat indices into the EXTENDED local array for a window at global origin `lo` (periodic)."""
        gx = (lo[0] + onp.arange(n)) % self.shape[0]
        lx = (gx - (self.x0 - self.H)) % self.shape[0]
        assert lx.max() < self.lshape[0], ("window outside the halo", lo, n, self.x0, self.nx, self.H)
        idx = [lx] + [(lo[a] + onp.arange(n)) % self.shape[a] for a in (1, 2)]
        return onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), self.lshape).reshape(-1).astype(onp.int64)

    def axes(self, lo, n):
        """per-axis indices (3, n) int32 into the EXTENDED local array for a window at global origin `lo`."""
        gx = (lo[0] + onp.arange(n)) % self.shape[0]
        lx = (gx - (self.x0 - self.H)) % self.shape[0]
        assert lx.max() < self.lshape[0], ("window outside the halo", lo, n, self.x0, self.nx, self.H)
        return onp.stack([lx] + [(lo[a] + onp.arange(n)) % self.shape[a] for a in (1, 2)]).astype(onp.int32)

    # ---- neighbour exchange along x (ring): send `to_right` to rank+1 and `to_left` to rank-1; returns
    # (from_left, from_right) = (what rank-1 sent right, what rank+1 sent left)
    def _swap(self, to_right, to_left):
        if DI.NPROC == 1:
            return to_right, to_left                     # both neighbours are the rank itself (periodic)
        P = DI.NPROC
        if DI.MPI_ON:                                    # LH_TRANSPORT=mpi: two host Sendrecv
            return DI.swap([(i, (i + 1) % P) for i in range(P)], [(i, (i - 1) % P) for i in range(P)], onp.asarray(to_right), onp.asarray(to_left))
        if self._perm is None:
            fwd = [(i, (i + 1) % P) for i in range(P)]
            bwd = [(i, (i - 1) % P) for i in range(P)]
            self._perm = jax.pmap(lambda r, l: (jax.lax.ppermute(r, "p", fwd), jax.lax.ppermute(l, "p", bwd)),
                                  axis_name="p", devices=self._pd)
        from_left, from_right = self._perm(onp.asarray(to_right)[None], onp.asarray(to_left)[None])
        return onp.asarray(from_left.addressable_shards[0].data)[0], onp.asarray(from_right.addressable_shards[0].data)[0]

    def pre(self, x):
        """owned (..., nx, NY, NZ) -> extended (..., nx + 2H, NY, NZ): halo from the neighbours."""
        x = onp.asarray(x)
        H = self.H
        from_left, from_right = self._swap(x[..., -H:, :, :], x[..., :H, :, :])
        return onp.concatenate([from_left, x, from_right], axis=-3)

    # ---- arrays on the GPU (2026-10-24, LA_DRIVER_DEV=gpu / LH_OUT_GPU, one process: the periodic halo on the device, no host copy;
    # 2026-11-18, any number of processes: the halo slabs travel device to device by ppermute (_swap_dev), only the halo rows move).
    # Same values as pre / post.
    def _swap_dev(self, to_right, to_left):
        if DI.NPROC == 1:
            return to_right, to_left
        return _dev_swap(self, "x", to_right, to_left, [(i, (i + 1) % DI.NPROC) for i in range(DI.NPROC)],
                         [(i, (i - 1) % DI.NPROC) for i in range(DI.NPROC)])

    def pre_dev(self, x):
        H = self.H
        if DI.NPROC == 1:
            return jnp.concatenate([x[..., -H:, :, :], x, x[..., :H, :, :]], axis=-3)
        fl, fr = self._swap_dev(x[..., -H:, :, :], x[..., :H, :, :])
        return _cat3(fl, x, fr, -3)

    def post_dev(self, xe):
        H, nx = self.H, self.nx
        if DI.NPROC == 1:
            out = xe[..., H:H + nx, :, :]
            out = out.at[..., :H, :, :].add(xe[..., -H:, :, :])
            return out.at[..., -H:, :, :].add(xe[..., :H, :, :])
        fl, fr = self._swap_dev(xe[..., -H:, :, :], xe[..., :H, :, :])
        return _fold_add(xe, fl, fr, H, nx, xe.ndim - 3)

    def post(self, xe):
        """extended -> owned, halo contributions added onto their owners (the adjoint of pre)."""
        xe = onp.asarray(xe)
        H = self.H
        out = onp.array(xe[..., H:H + self.nx, :, :])
        from_left, from_right = self._swap(xe[..., -H:, :, :], xe[..., :H, :, :])
        # my right halo belongs to rank+1's first H cells: rank-1's right halo arrives as `from_left`
        out[..., :H, :, :] += from_left
        out[..., -H:, :, :] += from_right
        return out


class BlockFrame:
    """rank's BLOCK [x0, x0 + nx) x [y0, y0 + ny) x [z0, z0 + nz) of whole chunks, extended by H halo cells on every face (2026-11-14,
    user: "build out the multi-host harness"): the 3-D generalisation of SlabFrame, so a mosaic of NX x NY x NZ chunks runs on up to
    NX NY NZ processes, one GPU each (SlabFrame: at most NX). Process grid (PX, PY, PZ), rank = (ix PY + iy) PZ + iz. `pre` exchanges
    the halo in one pass per axis, each on the array the previous pass extended (edges and corners come along); `post` is its exact
    adjoint (the folds in reverse axis order). An axis with one process wraps periodically onto the rank's own block (all ones = the
    global model, the regression gate). PencilFrame = PZ = 1."""
    sharded = True

    def __init__(self, shape, grid, coord, H):
        self.shape = tuple(shape)
        self.grid, self.coord = tuple(grid), tuple(coord)
        assert all(n_ % p_ == 0 for n_, p_ in zip(self.shape, self.grid)), (self.shape, self.grid)
        self.n = tuple(n_ // p_ for n_, p_ in zip(self.shape, self.grid))
        self.o = tuple(c_ * n_ for c_, n_ in zip(self.coord, self.n))
        self.nx, self.ny, self.nz = self.n
        self.x0, self.y0, self.z0 = self.o
        self.H = H
        self.ext = tuple(p_ > 1 for p_ in self.grid) if any(p_ > 1 for p_ in self.grid) else (True, True, False)
        # the halo is carried along every SHARDED axis (and, with one process, along x and y like SlabFrame / PencilFrame)
        self.lshape = tuple(n_ + 2 * H if e_ else s_ for n_, e_, s_ in zip(self.n, self.ext, self.shape))
        self.oshape = tuple(n_ if e_ else s_ for n_, e_, s_ in zip(self.n, self.ext, self.shape))
        assert all(H <= n_ for n_, e_ in zip(self.n, self.ext) if e_), "the halo must come from the nearest neighbours only"
        assert int(onp.prod(self.grid)) == DI.NPROC, (grid, DI.NPROC)
        assert all(n_ == s_ for n_, e_, s_ in zip(self.n, self.ext, self.shape) if not e_), "an unsharded axis is held whole"
        self._pd = _proc_devices() if DI.NPROC > 1 and not DI.MPI_ON else None
        self._perm = {}

    def owns(self, c, C):
        return all(o_ <= c_ * C < o_ + n_ for c_, o_, n_ in zip(c, self.o, self.n))

    def _loc(self, a, lo, n):
        g = (lo + onp.arange(n)) % self.shape[a]
        if not self.ext[a]:
            return g
        lx = (g - (self.o[a] - self.H)) % self.shape[a]
        assert lx.max() < self.lshape[a], ("window outside the halo", a, lo, n, self.o, self.H)
        return lx

    def ravel(self, lo, n):
        idx = [self._loc(a, lo[a], n) for a in range(3)]
        return onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), self.lshape).reshape(-1).astype(onp.int64)

    def axes(self, lo, n):
        return onp.stack([self._loc(a, lo[a], n) for a in range(3)]).astype(onp.int32)

    def _rank(self, c):
        PX, PY, PZ = self.grid
        return ((c[0] % PX) * PY + (c[1] % PY)) * PZ + (c[2] % PZ)

    def _swap(self, axis, to_plus, to_minus):
        """send `to_plus` to the +axis neighbour and `to_minus` to the -axis one; returns (from_minus, from_plus)."""
        if self.grid[axis] == 1:
            return to_plus, to_minus                         # both neighbours along this axis are the rank itself (periodic)
        if DI.MPI_ON:                                    # LH_TRANSPORT=mpi: two host Sendrecv with the +axis / -axis neighbours
            cs = [(i, j, k) for i in range(self.grid[0]) for j in range(self.grid[1]) for k in range(self.grid[2])]
            sh = lambda c, s: tuple(v + (s if a == axis else 0) for a, v in enumerate(c))
            return DI.swap([(self._rank(c), self._rank(sh(c, 1))) for c in cs], [(self._rank(c), self._rank(sh(c, -1))) for c in cs],
                           onp.asarray(to_plus), onp.asarray(to_minus))
        if axis not in self._perm:
            cs = [(i, j, k) for i in range(self.grid[0]) for j in range(self.grid[1]) for k in range(self.grid[2])]
            sh = lambda c, s: tuple(v + (s if a == axis else 0) for a, v in enumerate(c))
            fwd = [(self._rank(c), self._rank(sh(c, 1))) for c in cs]
            bwd = [(self._rank(c), self._rank(sh(c, -1))) for c in cs]
            self._perm[axis] = jax.pmap(lambda u, v: (jax.lax.ppermute(u, "p", fwd), jax.lax.ppermute(v, "p", bwd)),
                                        axis_name="p", devices=self._pd)
        fm, fp = self._perm[axis](onp.asarray(to_plus)[None], onp.asarray(to_minus)[None])
        return onp.asarray(fm.addressable_shards[0].data)[0], onp.asarray(fp.addressable_shards[0].data)[0]

    @staticmethod
    def _sl(nd, axis, s):
        idx = [slice(None)] * nd
        idx[axis] = s
        return tuple(idx)

    def pre(self, x):
        """owned (..., oshape) -> extended (..., lshape)."""
        x = onp.asarray(x)
        H = self.H
        for a in range(3):
            if not self.ext[a]:
                continue
            ax = x.ndim - 3 + a
            fm, fp = self._swap(a, x[self._sl(x.ndim, ax, slice(-H, None))], x[self._sl(x.ndim, ax, slice(0, H))])
            x = onp.concatenate([fm, x, fp], axis=ax)
        return x

    def post(self, xe):
        """extended -> owned, every halo contribution added onto its owner (the exact adjoint of pre)."""
        x = onp.asarray(xe)
        H = self.H
        for a in (2, 1, 0):
            if not self.ext[a]:
                continue
            ax, n_ = x.ndim - 3 + a, self.n[a]
            out = onp.array(x[self._sl(x.ndim, ax, slice(H, H + n_))])
            fm, fp = self._swap(a, x[self._sl(x.ndim, ax, slice(-H, None))], x[self._sl(x.ndim, ax, slice(0, H))])
            out[self._sl(x.ndim, ax, slice(0, H))] += fm
            out[self._sl(x.ndim, ax, slice(-H, None))] += fp
            x = out
        return x

    def _swap_dev(self, axis, to_plus, to_minus):
        if self.grid[axis] == 1:
            return to_plus, to_minus
        cs = [(i, j, k) for i in range(self.grid[0]) for j in range(self.grid[1]) for k in range(self.grid[2])]
        sh = lambda c, s: tuple(v + (s if a == axis else 0) for a, v in enumerate(c))
        return _dev_swap(self, axis, to_plus, to_minus, [(self._rank(c), self._rank(sh(c, 1))) for c in cs],
                         [(self._rank(c), self._rank(sh(c, -1))) for c in cs])

    def pre_dev(self, x):
        """pre on the device (one process: the periodic wrap; several: halo slabs by device ppermute)."""
        H = self.H
        for a in range(3):
            if self.ext[a]:
                ax = x.ndim - 3 + a
                fm, fp = self._swap_dev(a, x[self._sl(x.ndim, ax, slice(-H, None))], x[self._sl(x.ndim, ax, slice(0, H))])
                x = _cat3(fm, x, fp, ax)
        return x

    def post_dev(self, xe):
        """post on the device: the exact adjoint of pre_dev."""
        H, x = self.H, xe
        for a in (2, 1, 0):
            if self.ext[a]:
                ax, n_ = x.ndim - 3 + a, self.n[a]
                fm, fp = self._swap_dev(a, x[self._sl(x.ndim, ax, slice(-H, None))], x[self._sl(x.ndim, ax, slice(0, H))])
                x = _fold_add(x, fm, fp, H, n_, ax)
        return x


# ---- device-side halo exchange (2026-11-18): one pmap of two ppermutes over the processes' first devices, per (frame, axis, shape);
# the inputs stay on the rank's first device (no host staging), and so do the outputs.
_SWAPS = {}


def _dev_swap(frame, axis, to_plus, to_minus, fwd, bwd):
    """send to_plus along `fwd`, to_minus along `bwd` (ppermute pairs over process ranks); -> (from_minus, from_plus) on this rank's
    first device."""
    if DI.MPI_ON:                                        # LH_TRANSPORT=mpi: stage the halo slabs through the host, back onto this device
        d0 = jax.local_devices()[0]
        fm, fp = DI.swap(fwd, bwd, onp.asarray(to_plus), onp.asarray(to_minus))
        return jax.device_put(fm, d0), jax.device_put(fp, d0)
    key = (id(frame), axis)
    if key not in _SWAPS:
        pd = frame._pd if frame._pd is not None else _proc_devices()
        _SWAPS[key] = (frame, pd, jax.pmap(lambda u, v: (jax.lax.ppermute(u, "p", fwd), jax.lax.ppermute(v, "p", bwd)),
                                           axis_name="p", devices=pd))
    _, pd, pm = _SWAPS[key]
    d0 = pd[DI.RANK]
    # the inputs (halo slabs only) are staged through the host, as every other cross-process pmap here does: committed device arrays
    # handed to the multi-process pmap segfaulted (4-node job 61564424, 2026-11-18)
    put = lambda a: onp.asarray(a)[None]
    fm, fp = pm(put(to_plus), put(to_minus))
    take = lambda r: [s_ for s_ in r.addressable_shards if s_.device == d0][0].data[0]
    return take(fm), take(fp)


_cat3 = jax.jit(lambda a, b, c, ax: jnp.concatenate([a, b, c], axis=ax), static_argnums=3)


def _fold_add_impl(x, fm, fp, H, n_, ax):
    sl = lambda s_: tuple(slice(None) if i != ax else s_ for i in range(x.ndim))
    out = x[sl(slice(H, H + n_))]
    out = out.at[sl(slice(0, H))].add(fm)
    return out.at[sl(slice(n_ - H, n_))].add(fp)


_fold_add = jax.jit(_fold_add_impl, static_argnums=(3, 4, 5), donate_argnums=())


def block_grid(nchunks, nproc):
    """the process grid (PX, PY, PZ) for a mosaic of nchunks = (cx, cy, cz) chunks on nproc processes: each P_a divides c_a, the
    product is nproc, and the blocks are as cubic as possible (fewest halo cells); None if no such grid."""
    best = None
    for px in range(1, nchunks[0] + 1):
        for py in range(1, nchunks[1] + 1):
            if nproc % (px * py):
                continue
            pz = nproc // (px * py)
            if pz > nchunks[2] or any(c_ % p_ for c_, p_ in zip(nchunks, (px, py, pz))):
                continue
            blk = [c_ // p_ for c_, p_ in zip(nchunks, (px, py, pz))]
            surf = blk[0] * blk[1] + blk[1] * blk[2] + blk[0] * blk[2]
            if best is None or surf < best[0]:
                best = (surf, (px, py, pz))
    return None if best is None else best[1]


class DistFFT:
    """rfftn / irfftn of a field sharded in x (owned slab (nx, NY, NZ)); spectrum sharded in k_y:
    (NX, NY / P, NZ // 2 + 1). With one process: plain rfftn / irfftn on GPU 0."""

    def __init__(self, shape, nx, keep_gpu=False):
        self.shape, self.nx = tuple(shape), nx
        NX, NY, NZ = self.shape
        P = DI.NPROC
        assert NY % P == 0
        self.ny = NY // P
        self.y0 = DI.RANK * self.ny
        if P == 1:
            d0 = jax.local_devices()[0]
            cpu = jax.local_devices(backend="cpu")[0]
            self._f = jax.jit(lambda x: jnp.fft.rfftn(x))
            self._i = jax.jit(lambda X: jnp.fft.irfftn(X, s=self.shape).astype(jnp.float32))
            if keep_gpu:                                     # LA_DRIVER_DEV=gpu: the driver's fields live on GPU 0 (no host round trip)
                self.rf = lambda x: self._f(jax.device_put(jnp.asarray(x), d0))
                self.irf = lambda X: self._i(jax.device_put(jnp.asarray(X), d0))
                return
            self.rf = lambda x: jax.device_put(self._f(jax.device_put(jnp.asarray(x), d0)), cpu)
            self.irf = lambda X: jax.device_put(self._i(jax.device_put(jnp.asarray(X), d0)), cpu)
            return
        assert not DI.MPI_ON, ("the distributed FFT of the inference driver is not ported to LH_TRANSPORT=mpi (its replacement is the "
                               "FFT-free inference layer, DIFFPM_DESIGN.md sec 14 step 7); the forward / gradient model does not use it")
        pd = _proc_devices()

        def fwd(x):
            a = jnp.fft.fft(jnp.fft.rfft(x, axis=2), axis=1)                        # (nx, NY, NZh)
            a = jax.lax.all_to_all(a, "p", split_axis=1, concat_axis=0, tiled=True)  # (NX, ny, NZh)
            return jnp.fft.fft(a, axis=0)

        def inv(X):
            a = jnp.fft.ifft(X, axis=0)
            a = jax.lax.all_to_all(a, "p", split_axis=0, concat_axis=1, tiled=True)  # (nx, NY, NZh)
            return jnp.fft.irfft(jnp.fft.ifft(a, axis=1), n=NZ, axis=2).astype(jnp.float32)
        pf = jax.pmap(fwd, axis_name="p", devices=pd)
        pi = jax.pmap(inv, axis_name="p", devices=pd)
        if keep_gpu:                                         # 2026-11-18: the GPU driver with several processes -- in and out on this rank's GPU 0
            d0 = pd[DI.RANK]
            put = lambda a: onp.asarray(a)[None]          # host-staged input (see _dev_swap); the output stays on the device
            tk = lambda r: [s_ for s_ in r.addressable_shards if s_.device == d0][0].data[0]
            self.rf = lambda x: tk(pf(put(x)))
            self.irf = lambda X: tk(pi(put(X)))
            return
        cpu = jax.local_devices(backend="cpu")[0]
        take = lambda r: jax.device_put(jnp.asarray(r.addressable_shards[0].data)[0], cpu)
        self.rf = lambda x: take(pf(onp.asarray(x)[None]))
        self.irf = lambda X: take(pi(onp.asarray(X)[None]))

    def kgrid(self, dx):
        """|k| and the half-spectrum weights on THIS rank's spectral block (float32)."""
        NX, NY, NZ = self.shape
        kx = 2 * onp.pi * onp.fft.fftfreq(NX, dx).astype(onp.float32)
        ky = 2 * onp.pi * onp.fft.fftfreq(NY, dx).astype(onp.float32)[self.y0:self.y0 + self.ny]
        kz = 2 * onp.pi * onp.fft.rfftfreq(NZ, dx).astype(onp.float32)
        K = onp.sqrt(kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2)
        wH = onp.full(K.shape, 2.0, onp.float32)
        wH[..., 0] = 1.0
        if NZ % 2 == 0:
            wH[..., -1] = 1.0
        return K, wH
