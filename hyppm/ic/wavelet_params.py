"""The wavelet PARAMETER layer on a sharded frame (DIFFPM_DESIGN.md section 14, step 2 second half).

The engine's interface stays "the rank's OWNED block of the fine white noise" (it exchanges that block's halo itself). This layer puts
the parameters one rotation earlier: each rank owns, for its block, the scaling coefficients c at level L and the detail coefficients
d_l (7 sub-bands) at levels 1 .. L (hyppm/ic/wavelet.py: orthonormal coif3; unit Gaussian prior on every coefficient), and

    to_eps(c, det)      -> the owned noise block        (coefficient halos of H cells per level from the neighbours, then VALID
                                                          window synthesis: exactly the periodic global transform's values)
    to_coef_grad(g_eps) -> (g_c, g_det)                  (the exact transpose: VJP of the window synthesis on the halo-extended
                                                          coefficient blocks, folded onto their owners)

A level whose details a region does not carry is passed as None (zeros): that region is one tier coarser. The halo per level is small
(a fine sample 2 t + p reads coarse samples t - 5 .. t + 3): H = 12 cells of each level covers any number of levels.
The frames of the coarse levels are the fine frame's own class on the level's lattice (shard.BlockFrame / SlabFrame / GlobalFrame), so the
exchange is whatever transport the run uses (LH_TRANSPORT).
"""
from __future__ import annotations

import numpy as onp
import jax
import jax.numpy as jnp

from . import wavelet as wv
from hyppm.lightcone import shard as SH, dist as DI

H_COEF = 12


class WaveletParams:
    def __init__(self, frame, levels, name="coif3", dtype=jnp.float32):
        self.frame, self.L, self.name, self.dtype = frame, int(levels), name, dtype
        shape = tuple(frame.shape)
        f = 2 ** self.L
        self.sharded = bool(getattr(frame, "sharded", False))
        if self.sharded:
            own_o = (frame.x0, getattr(frame, "y0", 0), getattr(frame, "z0", 0))
            own_n = tuple(frame.oshape)
            assert all(o % f == 0 and n % f == 0 for o, n in zip(own_o, own_n)), ("owned blocks must be aligned to 2^levels", own_o, own_n)
        else:
            own_o, own_n = (0, 0, 0), shape
        assert all(s % f == 0 for s in shape), (shape, f)
        self.own_o, self.own_n = own_o, own_n
        self.frames = []                                           # index l - 1: the frame of level l's lattice
        for l in range(1, self.L + 1):
            s = 2 ** l
            shp = tuple(v // s for v in shape)
            if not self.sharded:
                self.frames.append(None)
            elif isinstance(frame, SH.BlockFrame):
                self.frames.append(SH.BlockFrame(shp, frame.grid, frame.coord, H_COEF))
            else:
                self.frames.append(SH.SlabFrame(shp, frame.x0 // s, frame.nx // s, H_COEF))
        self._syn = jax.jit(self._synth_owned)
        self._vjp = jax.jit(lambda cw, dw, g: jax.vjp(self._synth_owned, cw, dw)[1](g))

    # ---- shapes of what a rank owns
    def shapes(self):
        """(shape of c, [shape of d_1, ..., d_L]) on this rank."""
        return (tuple(n // 2 ** self.L for n in self.own_n),
                [(7,) + tuple(n // 2 ** l for n in self.own_n) for l in range(1, self.L + 1)])

    def _ext_axes(self, l):
        fr = self.frames[l - 1]
        return [fr.lshape[a] != fr.oshape[a] for a in range(3)]

    def _synth_owned(self, cw, dw):
        """halo-extended coefficient blocks -> the owned fine block. Extended axes carry H_COEF cells on both sides; an axis the frame
        does not shard is held whole (periodic): it is wrapped here by H_COEF so every axis is treated alike."""
        def wrap(a, l):
            ext = self._ext_axes(l) if self.sharded else [False] * 3
            for ax in range(3):
                if not ext[ax]:
                    i = a.ndim - 3 + ax
                    n = a.shape[i]
                    idx = (jnp.arange(-H_COEF, n + H_COEF)) % n
                    a = jnp.take(a, idx, axis=i)
            return a
        lo = (0, 0, 0)
        boxes = wv.window_boxes(lo, self.own_n, self.L, self.name)      # relative to the owned block's origin (aligned to 2^L)
        cut = lambda a, l: a[..., boxes[l - 1][0][0] + H_COEF:boxes[l - 1][1][0] + H_COEF,
                             boxes[l - 1][0][1] + H_COEF:boxes[l - 1][1][1] + H_COEF,
                             boxes[l - 1][0][2] + H_COEF:boxes[l - 1][1][2] + H_COEF]
        c = cut(wrap(cw, self.L), self.L)
        det = [None if d is None else cut(wrap(d, l), l) for l, d in zip(range(1, self.L + 1), dw)]
        return wv.synthesize_window(c, det, lo, self.own_n, self.name)

    def _pre(self, a, l):
        if not self.sharded:
            return jnp.asarray(a, self.dtype)
        return jnp.asarray(self.frames[l - 1].pre(onp.asarray(a)), self.dtype)

    def _post(self, a, l):
        if not self.sharded:
            return onp.asarray(a)
        return self.frames[l - 1].post(onp.asarray(a))

    def to_eps(self, c, det):
        """owned coefficient blocks -> the owned noise block (host array)."""
        cw = self._pre(c, self.L)
        dw = [None if d is None else self._pre(d, l) for l, d in zip(range(1, self.L + 1), det)]
        return onp.asarray(self._syn(cw, dw))

    def to_coef_grad(self, g_eps, det_present=None):
        """the transpose of to_eps: the gradient with respect to the owned noise block -> (g_c, [g_d_l or None])."""
        present = [True] * self.L if det_present is None else list(det_present)
        sc, sd = self.shapes()
        ext = lambda shp, l: tuple(shp[:-3]) + (tuple(self.frames[l - 1].lshape) if self.sharded else tuple(shp[-3:]))
        cw = jnp.zeros(ext(sc, self.L), self.dtype)
        dw = [jnp.zeros(ext(s, l), self.dtype) if p else None for l, s, p in zip(range(1, self.L + 1), sd, present)]
        gc, gd = self._vjp(cw, dw, jnp.asarray(g_eps, self.dtype))
        return self._post(gc, self.L), [None if g is None else self._post(g, l) for l, g in zip(range(1, self.L + 1), gd)]
