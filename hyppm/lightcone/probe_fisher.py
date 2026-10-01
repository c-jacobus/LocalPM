"""Model-specific, taper-resolved likelihood Fisher by Gauss-Newton shell probes -- the mass matrix a
chunked HMC should use, measured on ITS OWN model and geometry (the RES = 128 box's
`fisher_taper.json` ratio does not transfer: on a Gpc lightcone it under-masses the large scales by
~10^3, GRAVITY_SPLIT_RESULTS "Scaling the lightcone inference").

For a Gaussian likelihood L = (1/2N) sum_k wH W(k) |FFT(a g(x)) - D_k|^2 (a: a real-space weight, the
noise whitening), the Gauss-Newton curvature along a probe v is
    v^T H_W v = (1/N) sum_k wH W(k) |FFT(a J v)|^2,
linear in the taper W, so ONE Jacobian-vector product per probe gives every level at once. J v is a
central difference of the forward model (2 forwards; no gradients). v: unit-norm random-phase field
on a |k| shell, so v^T H v is that shell's mean per-mode curvature in the sampler's (unit-prior) units.
"""
import time

import numpy as onp
import jax.numpy as jnp


def level_fisher(fwd_g, x, a, tapers, wH, K, edges, shape, h=1e-2, seed=42, log=print, dt=jnp.float32):
    """fwd_g(x) -> galaxy field; a: real-space whitening weight (array or scalar); tapers: list of |W_l|^2
    on the rfft grid (host arrays). Returns (centers (S,), F (L, S))."""
    rf = jnp.fft.rfftn
    irf = lambda X: jnp.fft.irfftn(X, s=shape).astype(dt)
    N = float(onp.prod(shape))
    prng = onp.random.default_rng(seed)
    wHh = onp.asarray(wH, onp.float64)
    cen, rows = [], []
    t0 = time.time()
    for lo, hi in zip(edges[:-1], edges[1:]):
        mk = (K >= lo) & (K < hi)
        if not mk.any():
            continue
        v = irf(jnp.asarray(onp.where(mk, onp.exp(2j * onp.pi * prng.random(K.shape)), 0.0)))
        v = v / jnp.sqrt(jnp.sum(v * v, dtype=jnp.float64)).astype(dt)
        jv = (fwd_g(x + h * v) - fwd_g(x - h * v)) / (2 * h)
        p = onp.asarray(jnp.abs(rf(a * jv)) ** 2, onp.float64) * wHh / N
        rows.append([float((p * onp.asarray(t)).sum()) for t in tapers])
        cen.append(float(onp.sqrt(lo * hi)))
        log(f"  [probe-fisher] k [{lo:.4f}, {hi:.4f}): F_level = " + " ".join(f"{r:.3e}" for r in rows[-1])
            + f"  ({time.time() - t0:.0f}s)")
    return onp.asarray(cen), onp.asarray(rows).T


def fisher_grid(cen, F, K, w):
    """sum_l w_l F_l, log-log interpolated across shell centres onto the grid |k| (clamped at the ends)."""
    Fw = onp.maximum((onp.asarray(w)[:, None] * F).sum(0), 1e-10)
    Kc = onp.clip(K, cen[0], cen[-1])
    return onp.where(K > 0, onp.exp(onp.interp(onp.log(Kc), onp.log(cen), onp.log(Fw))), 0.0)


EDGES = [0.0, 0.025, 0.058, 0.133, 0.305, 0.701, 10.0]
