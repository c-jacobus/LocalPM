"""Multi-channel TSC scatter that shares its stencil across channels, in plain JAX ops.

WHY. `paint_profile_forward.py` put the deposit at 81.5% of a gradient; the SVD factorization
(`paint_deposit.deposit_los_svd`) cut it to 36-45% by reducing 21 scatters to 6. What remains is
those 6 scatters and their VJPs, and a direct measurement says where that cost sits: a single TSC
scatter of 2.1M particles onto 128^3 costs **0.101 s forward and 0.658 s backward** -- 6.5x --
and asking for the position gradient alone (0.631 s) costs essentially the same as asking for
position AND weight together (0.658 s). **Two gathers for the price of one means the backward is
dominated by recomputing the stencil indices and TSC weights, not by the gathers' memory
traffic.** (float32 confirms it from the other side: 0.594 s, only 1.11x, so it is not
bandwidth-bound.)

DISCO-DJ cannot exploit that: `scatter` takes a single-channel weight (multi-column weight and
multi-channel gather both fail outright), and its `scatter_bwd` issues two independent
`scatter_or_gather_core` calls that each rebuild the stencil. So M channels pay M full stencil
constructions in the forward and 2M in the backward.

HOW. Write the scatter as ordinary JAX index arithmetic plus `.at[].add()`, with the channel axis
inside. Then there is no `custom_vjp` boundary, autodiff differentiates one graph, and the shared
index/weight computation is available for CSE across every channel and across both VJPs. The
derivative structure is exactly right for free: with `ic = round(g)` and `d = g - ic`,
`d(round)/dg = 0` so `dd/dg = 1`, which is the correct TSC position derivative.

TSC (quadratic B-spline) weights, per axis, for cells `ic-1, ic, ic+1` with `d = g - ic` in
`[-1/2, 1/2]`:  `(1/2-d)^2/2`,  `3/4 - d^2`,  `(1/2+d)^2/2`  -- summing to 1 identically.
"""
import numpy as onp
import jax
import jax.numpy as jnp

_OFF = onp.array([-1, 0, 1])


def _tsc_1d(d):
    """Per-axis TSC weights for offsets (-1, 0, +1); `d = g - round(g)` in [-1/2, 1/2]."""
    return jnp.stack([0.5 * (0.5 - d) ** 2, 0.75 - d ** 2, 0.5 * (0.5 + d) ** 2], axis=-1)


def scatter_multi(positions, weights, res, boxsize, chunk=None):
    """TSC-deposit `weights` (n, C) at `positions` (n, 3) onto C meshes, sharing the stencil.

    Returns `(C, res, res, res)`. Differentiable in both arguments by ordinary autodiff.
    `chunk` splits the particle loop to bound the peak size of the (n, 27) intermediates; it
    changes nothing about the result.
    """
    n, C = weights.shape
    g = positions * (res / boxsize)
    out = jnp.zeros((C, res ** 3), dtype=weights.dtype)
    step = n if chunk is None else int(chunk)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        gc = g[lo:hi]
        ic = jnp.round(gc)
        d = gc - ic
        w = _tsc_1d(d)                                   # (m, 3, 3) axis x offset
        base = ic.astype(jnp.int32)
        # (m, 3, 3, 3) outer product of the three axes' weights, and the matching flat index
        wt = (w[:, 0, :, None, None] * w[:, 1, None, :, None] * w[:, 2, None, None, :])
        ix = jnp.mod(base[:, 0, None] + _OFF[None, :], res)
        iy = jnp.mod(base[:, 1, None] + _OFF[None, :], res)
        iz = jnp.mod(base[:, 2, None] + _OFF[None, :], res)
        idx = ((ix[:, :, None, None] * res + iy[:, None, :, None]) * res
               + iz[:, None, None, :]).reshape(hi - lo, 27)
        wt = wt.reshape(hi - lo, 27)
        for c in range(C):
            out = out.at[c].add(
                jnp.zeros(res ** 3, dtype=weights.dtype).at[idx.reshape(-1)].add(
                    (wt * weights[lo:hi, c:c + 1]).reshape(-1)))
    return out.reshape(C, res, res, res)


def scatter_multi_flat(positions, weights, res, boxsize, chunk=None, n_channels=None,
                       dtype=None, remat=None):
    """Same, but accumulating directly into one (C, res^3) buffer -- fewer temporaries.

    `weights` may be either an (n, C) array OR a callable `(lo, hi) -> (hi-lo, C)` that BUILDS
    that slice on demand. The callable form exists because the array form is what actually
    blocks RES=512: the (n, 27) stencil intermediates are already bounded by `chunk`, but six
    full-length float64 channel vectors are 6.4 GiB at 134.2M particles and the `jnp.stack` that
    forms them is another 6.4 GiB -- 12.8 GiB of avoidable residency that `chunk` cannot touch,
    measured as the RES=512 OOM (22.08 GiB requested). With the callable, only one chunk's worth
    of channel weights is ever live. Pass `n_channels` (and optionally `dtype`) with it, since
    the shape can no longer be read off the argument.
    """
    if callable(weights):
        if n_channels is None:
            raise ValueError("n_channels is required when `weights` is a callable")
        n, C = positions.shape[0], int(n_channels)
        wdtype = dtype or positions.dtype
        wslice = weights
    else:
        n, C = weights.shape
        wdtype = weights.dtype
        def wslice(lo, hi):
            return weights[lo:hi]
    step = n if chunk is None else int(chunk)
    if remat is None:
        remat = chunk is not None
    scale = res / boxsize

    def stencil(pos_c):
        """The (m, 27) TSC weights and flat mesh indices for one chunk of positions."""
        m = pos_c.shape[0]
        gc = pos_c * scale
        ic = jnp.round(gc)
        w = _tsc_1d(gc - ic)
        base = ic.astype(jnp.int32)
        wt = (w[:, 0, :, None, None] * w[:, 1, None, :, None]
              * w[:, 2, None, None, :]).reshape(m, 27)
        ix = jnp.mod(base[:, 0, None] + _OFF[None, :], res)
        iy = jnp.mod(base[:, 1, None] + _OFF[None, :], res)
        iz = jnp.mod(base[:, 2, None] + _OFF[None, :], res)
        flat = (((ix[:, :, None, None] * res + iy[:, None, :, None]) * res
                 + iz[:, None, None, :]).reshape(m, 27)).reshape(-1)
        return wt, flat

    # Checkpoint the STENCIL ONLY, never the accumulation. Wrapping the whole chunk body instead
    # forces each chunk to return a fresh (C, res^3) contribution to be summed, which destroys
    # the in-place `.at[].add()` accumulation and cost 40.6 GiB at RES=512 with C=6 -- worse than
    # no chunking. Checkpointing just the stencil keeps the single accumulator AND drops the
    # `(m, 27)` residuals from the backward, which is the whole point.
    sten = jax.checkpoint(stencil) if remat else stencil
    out = jnp.zeros((C, res ** 3), dtype=wdtype)
    for lo in range(0, n, step):
        hi = min(lo + step, n)
        wt, flat = sten(positions[lo:hi])
        wc = wslice(lo, hi)
        for c in range(C):
            out = out.at[c, flat].add((wt * wc[:, c:c + 1]).reshape(-1))
    return out.reshape(C, res, res, res)
