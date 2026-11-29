"""Block-owned white noise, generated ON DEMAND (DIFFPM_DESIGN.md sec 21, step 1; 2026-11-27).

The whole-box noise array is the largest host object of the graded light cone (the 2560^3 root: 62.5 GiB per process). Here the noise of a
periodic box of `shape` cells is DEFINED block by block: block (bi, bj, bk) of size `block`^3 is `jax.random.normal` of a counter-based key
fold_in(fold_in(fold_in(fold_in(key(seed), stream), bi), bj), bk) -- so any window can be produced anywhere (any GPU, any process, any order)
without storing the box, and is bit-identical wherever it is produced. `stream` separates independent fields (a tier's root noise, its 7
wavelet-detail fields, ...). A window that wraps the box or straddles blocks is assembled from the blocks it touches.

    bn = BlockNoise((n, n, n), block=256, seed=..., stream=...)
    w = bn.window(lo, size)          # (size_x, size_y, size_z) at lower corner lo (periodic), on the default / given device
    full = bn.full()                 # the whole box (gates at small sizes only)
"""
from __future__ import annotations

import os
import time
from collections import Counter

import numpy as onp
import jax
import jax.numpy as jnp

SYNC = os.environ.get("BN_SYNC", "0") == "1"           # profiling: block on every window so its time is measured (slows the pipeline)


def _stats_init(o):
    o.calls, o.t_window, o.sizes = 0, 0.0, Counter()


def stats(provs):
    """per provider: windows served, distinct sizes, blocks generated, seconds in window (synchronised only with BN_SYNC=1); then reset."""
    out = []
    for p in provs:
        out.append(dict(kind=type(p).__name__, calls=p.calls, generated=p.generated, t_window=round(p.t_window, 2), sizes=len(p.sizes),
                        top_sizes=[(list(k), v) for k, v in p.sizes.most_common(4)]))
        _stats_init(p)
        p.generated = 0
    return out


class BlockNoise:
    def __init__(self, shape, block=256, seed=0, stream=0, dtype=jnp.float32, lead=(), impl="threefry2x32", cache_blocks=64):
        self.shape = tuple(int(v) for v in shape)
        self.block = int(block)
        assert all(n % self.block == 0 for n in self.shape), (self.shape, self.block)
        self.nb = tuple(n // self.block for n in self.shape)
        self.dtype = dtype
        self.lead = tuple(lead)                                   # e.g. (7,) for the wavelet-detail fields of one tier
        # impl: the PRNG. "threefry2x32" (JAX's default; portable, bit-stable across backends) or "rbg" (XLA's RngBitGenerator: faster on
        # GPU, deterministic for a given backend / JAX version). The realisation depends on it: pin it per run.
        self.impl = impl
        self.key = jax.random.fold_in(jax.random.key(int(seed), impl=impl), int(stream))
        b, lead_ = self.block, self.lead

        @jax.jit
        def _blk(key, i, j, k):
            kk = jax.random.fold_in(jax.random.fold_in(jax.random.fold_in(key, i), j), k)
            return jax.random.normal(kk, lead_ + (b, b, b), dtype)
        self._blk = _blk
        # an LRU of generated blocks per device: overlapping windows (a tile's pass-1 and pass-2 windows, neighbouring tiles in a sweep)
        # reuse blocks instead of regenerating them; cache_blocks = 0 disables it. Values are identical either way (deterministic).
        from collections import OrderedDict
        self._cache, self.cache_blocks = OrderedDict(), int(cache_blocks)
        self.generated = 0
        _stats_init(self)

    def block_at(self, i, j, k):
        """block (i, j, k), indices taken periodically (on the current default device), through the per-device LRU."""
        ijk = (i % self.nb[0], j % self.nb[1], k % self.nb[2])
        dev = jax.config.jax_default_device
        key = ijk + (str(dev),)
        if self.cache_blocks and key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        v = self._make(ijk)
        self.generated += 1
        if self.cache_blocks:
            self._cache[key] = v
            while len(self._cache) > self.cache_blocks:
                self._cache.popitem(last=False)
        return v

    def drop(self):
        """free the cached blocks (e.g. once a tier's IC stage has consumed them)."""
        self._cache.clear()

    def _make(self, ijk):
        return self._blk(self.key, jnp.uint32(ijk[0]), jnp.uint32(ijk[1]), jnp.uint32(ijk[2]))

    def _runs(self, lo, size, axis):
        """[(block index, start in block, length)] covering cells lo .. lo + size - 1 along an axis (periodic)."""
        out, c, end = [], int(lo), int(lo) + int(size)
        while c < end:
            bi, s = divmod(c, self.block)
            ln = min(self.block - s, end - c)
            out.append((bi, s, ln))
            c += ln
        return out

    def window(self, lo, size, device=None):
        """cells lo .. lo + size - 1 (periodic). The touched blocks (in run order, wrapping) are stacked and the window is ONE dynamic slice
        of their contiguous union, by a program compiled per (blocks per axis, size) with the start offsets traced: an eager slice /
        concatenate per run compiled anew for every distinct run length (0.7 s per new shape: the whole cost of a cold window)."""
        t0 = time.time()
        b = self.block
        lo = [int(v) % n for v, n in zip(lo, self.shape)]
        size = tuple(int(v) for v in size)
        self.calls += 1
        self.sizes[(len(self.lead),) + size] += 1
        cnt = tuple((lo[a] % b + size[a] - 1) // b + 1 for a in range(3))
        b0 = [lo[a] // b for a in range(3)]
        blocks = [self.block_at(b0[0] + i, b0[1] + j, b0[2] + k) for i in range(cnt[0]) for j in range(cnt[1]) for k in range(cnt[2])]
        w = _assemble(cnt, size, len(self.lead))(tuple(blocks), jnp.asarray([lo[a] % b for a in range(3)], jnp.int32))
        if SYNC:
            jax.block_until_ready(w)
        self.t_window += time.time() - t0
        return jax.device_put(w, device) if device is not None else w

    def full(self, host=True):
        """the whole box (block by block onto the host: small gates only)."""
        out = onp.empty(self.lead + self.shape, onp.dtype(self.dtype))
        b = self.block
        for i in range(self.nb[0]):
            for j in range(self.nb[1]):
                for k in range(self.nb[2]):
                    out[(Ellipsis, slice(i * b, (i + 1) * b), slice(j * b, (j + 1) * b), slice(k * b, (k + 1) * b))] = \
                        onp.asarray(self.block_at(i, j, k))
        return out if host else jnp.asarray(out)


_ASM = {}


def _assemble(cnt, size, nl):
    """jitted: (blocks in (i, j, k) order, start offsets inside the first block) -> the window (lead + size)."""
    key = (cnt, size, nl)
    if key not in _ASM:
        def f(blocks, st):
            x = jnp.stack(blocks).reshape(cnt + blocks[0].shape)              # (cx, cy, cz, lead..., b, b, b)
            L = tuple(range(3, 3 + nl))
            x = x.transpose(L + (0, 3 + nl, 1, 4 + nl, 2, 5 + nl))
            b = blocks[0].shape[-1]
            x = x.reshape(x.shape[:nl] + tuple(c * b for c in cnt))
            return jax.lax.dynamic_slice(x, (jnp.int32(0),) * nl + tuple(st[a] for a in range(3)), x.shape[:nl] + size)
        _ASM[key] = jax.jit(f)
    return _ASM[key]


class BlockGrad:
    """the gradient w.r.t. a BlockNoise, OWNED per block: {(i, j, k): array (lead + (block,)*3)} on the host, filled by add_window (the transpose
    of BlockNoise.window). Only touched blocks exist; with block ownership over ranks each rank holds the blocks its windows touch."""

    def __init__(self, bn, offset=(0, 0, 0)):
        self.bn, self.blocks = bn, {}
        self.offset = tuple(int(v) for v in offset)      # LocalView: the rank-local window corners -> global (sec 21.4)

    def add_window(self, lo, cot):
        bn = self.bn
        cot = onp.asarray(cot)
        nl = len(bn.lead)
        size = cot.shape[nl:]
        lo = [(int(v) + o) % n for v, o, n in zip(lo, self.offset, bn.shape)]
        rx, ry, rz = (bn._runs(lo[a], size[a], a) for a in range(3))
        ox = 0
        for bi, sx, lx in rx:
            oy = 0
            for bj, sy, ly in ry:
                oz = 0
                for bk, sz, lz in rz:
                    key = (bi % bn.nb[0], bj % bn.nb[1], bk % bn.nb[2])
                    if key not in self.blocks:
                        self.blocks[key] = onp.zeros(bn.lead + (bn.block,) * 3, onp.float32)
                    self.blocks[key][(Ellipsis, slice(sx, sx + lx), slice(sy, sy + ly), slice(sz, sz + lz))] += \
                        cot[(Ellipsis, slice(ox, ox + lx), slice(oy, oy + ly), slice(oz, oz + lz))]
                    oz += lz
                oy += ly
            ox += lx

    def full(self):
        """the gradient on the whole box (gates at small sizes)."""
        bn, b = self.bn, self.bn.block
        out = onp.zeros(bn.lead + bn.shape, onp.float32)
        for (i, j, k), v in self.blocks.items():
            out[(Ellipsis, slice(i * b, (i + 1) * b), slice(j * b, (j + 1) * b), slice(k * b, (k + 1) * b))] += v
        return out


    def owned(self, frame, nproc=None, comm=None):
        """the gradient on this rank's OWNED box (frame.oshape), every rank's partial blocks summed onto the owners -- the block-owned
        replacement of frame.post (DIFFPM_DESIGN.md 21.4). Each held block is cut against every rank's owned box and the pieces are sent to
        their owners (one alltoall of (global corner, array) lists over MPI; with one process nothing moves). Same values as folding the
        halo-extended gradient, to float32 summation order."""
        boxes = owned_boxes(frame, nproc)
        out_by = [[] for _ in boxes]
        for (i, j, k), v in self.blocks.items():
            b = self.bn.block
            lo = (i * b, j * b, k * b)
            for r, (o, n) in enumerate(boxes):
                a0 = [max(lo[a], o[a]) for a in range(3)]
                a1 = [min(lo[a] + b, o[a] + n[a]) for a in range(3)]
                if all(a1[a] > a0[a] for a in range(3)):
                    out_by[r].append((tuple(a0), onp.ascontiguousarray(
                        v[(Ellipsis,) + tuple(slice(a0[a] - lo[a], a1[a] - lo[a]) for a in range(3))])))
        if comm is not None and len(boxes) > 1:
            recv = comm.alltoall(out_by)
            me = comm.Get_rank()
        else:
            recv, me = [out_by[0]], 0
        o, n = boxes[me]
        res = onp.zeros(self.bn.lead + tuple(n), onp.float32)
        for lst in recv:
            for a0, arr in lst:
                res[(Ellipsis,) + tuple(slice(a0[a] - o[a], a0[a] - o[a] + arr.shape[-3 + a]) for a in range(3))] += arr
        return res


class SubBox:
    """the periodic sub-box view used by the nested tiers: cell j of a box of `h` cells (per axis) = cell (offset + j) of the source provider
    `src` (a BlockNoise or another provider; itself periodic on its own, larger box). The child box wraps on ITS period h, which is how the
    nested tiers define their coarse coefficients (onion_forward.synth_blocked takes the parent's crop periodically)."""

    def __init__(self, src, offset, h):
        self.src, self.offset, self.h = src, tuple(int(v) for v in offset), tuple(int(v) for v in h)
        self.lead = src.lead

    def window(self, lo, size, device=None):
        """a request that crosses the child's period along an axis is answered by SAME-SHAPE fetches of the source (unshifted, and shifted
        back by one period) merged by a mask: every request compiles the same shapes as a non-wrapping one (splitting into runs compiled a
        new assembly for every split: 48 s of one-time compiles for four edge windows)."""
        size = tuple(int(v) for v in size)
        lo = tuple(int(v) % hh for v, hh in zip(lo, self.h))
        assert all(s_ <= hh for s_, hh in zip(size, self.h)), (size, self.h)
        sh = [[0] + ([-self.h[a]] if lo[a] + size[a] > self.h[a] else []) for a in range(3)]
        w = None
        for sx in sh[0]:
            for sy in sh[1]:
                for sz in sh[2]:
                    part = self.src.window((self.offset[0] + lo[0] + sx, self.offset[1] + lo[1] + sy, self.offset[2] + lo[2] + sz), size)
                    if len(sh[0]) * len(sh[1]) * len(sh[2]) == 1:
                        w = part
                        continue
                    m = _wrapmask(lo, size, self.h, (sx, sy, sz))
                    w = jnp.where(m, part, 0 if w is None else w)
        return jax.device_put(w, device) if device is not None else w


def _wrapmask(lo, size, h, shift):
    """cells j of a window at lo whose child index lo + j is below the period (shift 0) or at / above it (shift -h), per axis."""
    ms = []
    for a in range(3):
        j = onp.arange(size[a]) + lo[a]
        ms.append((j < h[a]) if shift[a] == 0 else (j >= h[a]))
    return jnp.asarray(ms[0][:, None, None] & ms[1][None, :, None] & ms[2][None, None, :])


class ComposedNoise(BlockNoise):
    """a nested tier's noise, ON DEMAND (DIFFPM_DESIGN.md 21.1, step 1b): the child box (n^3 cells, n = 2 h) is the one-level coif3 synthesis
    eps = W^T (c, d) of its coarse coefficients c = the parent's noise on the child's footprint (`parent` provider at parent-cell `offset`, wrapped
    on the child's period h -- exactly onion_forward.synth_blocked's convention) and its 7 detail fields d (a BlockNoise with lead (7,), its own
    stream; `detail_offset` places the child inside a larger detail box, ON_DETAIL_N). Like BlockNoise it is BLOCK-OWNED: block (i, j, k) is
    synthesised at one fixed shape from the coefficient windows the window form of the transform needs (wavelet.synthesize_window: a valid
    convolution, exact), kept in the per-device LRU, and every window is assembled from blocks -- so a cell has ONE value whichever tile asks
    (a per-window synthesis differs from the whole box at float32 roundoff, 7e-7: XLA picks its convolution per shape). Nothing whole-box exists;
    a grandchild composes this provider in turn. BlockGrad gives d/d eps per block of THIS tier's noise (the chain to (c, d) is the orthogonal
    analysis: not needed by the forward-only onion)."""

    def __init__(self, parent, offset, n, detail, detail_offset=(0, 0, 0), block=128, cache_blocks=128, owner=None, owner_gib=None):
        from collections import OrderedDict
        from hyppm.ic import wavelet as wv
        self.wv = wv
        self.shape = (int(n),) * 3 if onp.isscalar(n) else tuple(int(v) for v in n)
        h = tuple(v // 2 for v in self.shape)
        self.coarse = SubBox(parent, offset, h)
        self.det = SubBox(detail, detail_offset, h)
        assert detail.lead == (7,), detail.lead
        self.block = int(block)
        assert all(v % self.block == 0 for v in self.shape) and self.block % 2 == 0
        self.nb = tuple(v // self.block for v in self.shape)
        self.lead, self.dtype = (), detail.dtype
        b = self.block
        (self._a0, self._b0), = wv.window_boxes((0, 0, 0), (b,) * 3, 1)
        self._syn = jax.jit(lambda cw, dw: wv.synthesize_window(cw, [dw], (0, 0, 0), (b,) * 3))
        self._cache, self.cache_blocks = OrderedDict(), int(cache_blocks)
        self.generated = 0
        _stats_init(self)
        # owner = a list of devices (BN_OWNER=1 in the onion): every block is synthesised ONCE, on its owner device (blocks dealt round-robin in
        # Morton-free raster order), and KEPT there; a window on another device copies the block over NVLink. The per-device LRU alone
        # regenerated each block ~30x per pass on the graded 1280^3 tier: a device's consecutive tiles are two tiles apart (the engine deals a
        # 2 x 2 group, one tile per GPU), so its windows never overlap. Device memory: the whole box / n_devices (1280^3: 2 GiB per GPU).
        self.owner = list(owner) if owner else None
        self._own = {}
        # owner_gib: the device budget of the owned store per GPU; blocks beyond it are kept in PINNED HOST memory of the owner and copied in on
        # use (PCIe, ~3 ms per 256^3 block) -- the 2048 tier's tile window needs one 22 GiB temporary that the 3.4 GiB per GPU store denied.
        self.owner_bytes = None if owner_gib is None else float(owner_gib) * 2 ** 30
        self._used = {}
        self.spilled = 0

    def block_at(self, i, j, k):
        if not self.owner:
            return BlockNoise.block_at(self, i, j, k)
        ijk = (i % self.nb[0], j % self.nb[1], k % self.nb[2])
        v = self._own.get(ijk)
        if v is None:
            od = self.owner[(ijk[0] * self.nb[1] * self.nb[2] + ijk[1] * self.nb[2] + ijk[2]) % len(self.owner)]
            with jax.default_device(od):
                v = self._make(ijk)
            nb_ = v.size * v.dtype.itemsize
            if self.owner_bytes is not None and self._used.get(str(od), 0) + nb_ > self.owner_bytes:
                v = jax.device_put(v, jax.sharding.SingleDeviceSharding(od, memory_kind="pinned_host"))
                self.spilled += 1
            else:
                self._used[str(od)] = self._used.get(str(od), 0) + nb_
            self._own[ijk] = v
            self.generated += 1
        cur = jax.config.jax_default_device or jax.devices()[0]
        if cur in v.devices() and v.sharding.memory_kind != "pinned_host":
            return v
        return jax.device_put(v, jax.sharding.SingleDeviceSharding(cur, memory_kind="device"))

    def drop(self):
        """free the owned blocks (end of the tier)."""
        self._own.clear()
        self._cache.clear()
        self._used.clear()

    def _make(self, ijk):
        b = self.block
        a = tuple(v * b // 2 + self._a0[k] for k, v in enumerate(ijk))
        cs = tuple(bb - aa for aa, bb in zip(self._a0, self._b0))
        return self._syn(self.coarse.window(a, cs), self.det.window(a, cs))

def owned_boxes(frame, nproc=None):
    """[(origin, size)] of every rank's owned box, global cells, for SlabFrame / BlockFrame / a global (one-process) frame."""
    shape = tuple(frame.shape)
    if hasattr(frame, "grid"):                                         # BlockFrame: rank = (ix PY + iy) PZ + iz
        PX, PY, PZ = frame.grid
        n = tuple(s // p for s, p in zip(shape, frame.grid))
        return [((ix * n[0], iy * n[1], iz * n[2]), n) for ix in range(PX) for iy in range(PY) for iz in range(PZ)]
    if hasattr(frame, "nx") and hasattr(frame, "x0"):                  # SlabFrame: equal x-slabs in rank order
        P = int(nproc or round(shape[0] / frame.nx))
        return [((r * frame.nx, 0, 0), (frame.nx,) + shape[1:]) for r in range(P)]
    return [((0, 0, 0), shape)]


class LocalView:
    """a block-owned noise seen from one rank of a sharded frame (DIFFPM_DESIGN.md 21.4): window corners in the rank's HALO-EXTENDED local
    frame are shifted to global cells ((l + origin - H) mod n along every extended axis), so the IC cuts exactly the cells it would have read
    from the rank's halo-extended array -- produced on demand, nothing scattered or exchanged. Its gradient is a BlockGrad keyed by GLOBAL
    blocks (make_grad), reduced onto the owners by BlockGrad.owned."""

    def __init__(self, src, frame):
        self.src, self.frame = src, frame
        self.block, self.lead, self.dtype = src.block, src.lead, src.dtype
        ext = getattr(frame, "ext", None)
        if ext is None:                                                 # SlabFrame: x extended, y / z whole
            ext = (True, False, False)
        org = (frame.x0, getattr(frame, "y0", 0), getattr(frame, "z0", 0))
        self.offset = tuple((org[a] - frame.H) if ext[a] else 0 for a in range(3))
        self.shape = tuple(frame.lshape)

    def window(self, lo, size, device=None):
        return self.src.window(tuple(int(v) + o for v, o in zip(lo, self.offset)), size, device)

    def make_grad(self):
        return BlockGrad(self.src, offset=self.offset)

