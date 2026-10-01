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
        assert H <= nx, "the halo must come from the nearest neighbours only"
        self._pd = _proc_devices() if DI.NPROC > 1 else None
        self._perm = None

    def ravel(self, lo, n):
        """flat indices into the EXTENDED local array for a window at global origin `lo` (periodic)."""
        gx = (lo[0] + onp.arange(n)) % self.shape[0]
        lx = (gx - (self.x0 - self.H)) % self.shape[0]
        assert lx.max() < self.lshape[0], ("window outside the halo", lo, n, self.x0, self.nx, self.H)
        idx = [lx] + [(lo[a] + onp.arange(n)) % self.shape[a] for a in (1, 2)]
        return onp.ravel_multi_index(onp.meshgrid(*idx, indexing="ij"), self.lshape).reshape(-1).astype(onp.int64)

    # ---- neighbour exchange along x (ring): send `to_right` to rank+1 and `to_left` to rank-1; returns
    # (from_left, from_right) = (what rank-1 sent right, what rank+1 sent left)
    def _swap(self, to_right, to_left):
        if DI.NPROC == 1:
            return to_right, to_left                     # both neighbours are the rank itself (periodic)
        P = DI.NPROC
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


class DistFFT:
    """rfftn / irfftn of a field sharded in x (owned slab (nx, NY, NZ)); spectrum sharded in k_y:
    (NX, NY / P, NZ // 2 + 1). With one process: plain rfftn / irfftn on GPU 0."""

    def __init__(self, shape, nx):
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
            self.rf = lambda x: jax.device_put(self._f(jax.device_put(jnp.asarray(x), d0)), cpu)
            self.irf = lambda X: jax.device_put(self._i(jax.device_put(jnp.asarray(X), d0)), cpu)
            return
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
