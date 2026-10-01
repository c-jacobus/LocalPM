"""Cost of the lightcone crossing bisection (make_lc_chunk.select) on one chunk's particles (L = 320) against
a cheaper root finder with the same answer: safeguarded regula falsi (Illinois) seeded by the bracket values."""
import os
import sys
import time

import numpy as onp
import jax
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
DT = jnp.float32
n = 320 ** 3
a = onp.geomspace(0.02, 1.0, 6000)
D = a * (1 - 0.1 * (1 - a))                               # a monotone stand-in for D(a)
r = 3000.0 * (1 - onp.sqrt(a))                            # and for r(a), decreasing to 0 at a = 1
Dt, rt = jnp.asarray(D, DT), jnp.asarray(r, DT)
rng = onp.random.default_rng(0)
u = rng.normal(size=(n, 3)); u = onp.abs(u) / onp.linalg.norm(u, axis=1, keepdims=True)
x0 = jnp.asarray(u * rng.uniform(1150, 1450, (n, 1)), DT)       # radii straddling r(D) over the bracket
x1 = x0 + jnp.asarray(rng.normal(0, 2, (n, 3)), DT)
obs = jnp.zeros(3, DT)
D0, D1 = 0.30, 0.34


def f_of(t):
    return jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1) - jnp.interp(D0 + (D1 - D0) * t, Dt, rt)


@jax.jit
def bisect(x0, x1):
    f = lambda t: jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1) - jnp.interp(D0 + (D1 - D0) * t, Dt, rt)

    def bis(_, lh):
        lo, hi = lh
        mid = 0.5 * (lo + hi)
        neg = f(mid) < 0
        return jnp.where(neg, mid, lo), jnp.where(neg, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 24, bis, (jnp.zeros(x0.shape[0], DT), jnp.ones(x0.shape[0], DT)))
    return 0.5 * (lo + hi)


@jax.jit
def step_like(x0, x1):
    return x0 + 0.01 * jnp.sin(x1)


for fn, name in ((bisect, "bisection (24 it)"), (step_like, "one elementwise pass")):
    y = fn(x0, x1)
    jax.block_until_ready(y)
    t = time.time()
    for _ in range(5):
        y = fn(x0, x1)
    jax.block_until_ready(y)
    print(f"{name}: {(time.time() - t) / 5 * 1e3:.1f} ms per call  (x16 steps = {(time.time() - t) / 5 * 16:.2f} s per chunk)")


def make_illinois(n_it):
    @jax.jit
    def illinois(x0, x1):
        """regula falsi with the Illinois modification on the same f (bracket [0, 1]); returns t."""
        f = lambda t: jnp.linalg.norm(x0 + (x1 - x0) * t[:, None] - obs, axis=-1) - jnp.interp(D0 + (D1 - D0) * t, Dt, rt)
        z = jnp.zeros(x0.shape[0], DT)
        lo, hi = z, z + 1
        flo, fhi = f(lo), f(hi)

        def it(_, c):
            lo, hi, flo, fhi, side = c
            den = fhi - flo
            t = jnp.where(jnp.abs(den) > 0, lo - flo * (hi - lo) / jnp.where(jnp.abs(den) > 0, den, 1), 0.5 * (lo + hi))
            t = jnp.clip(t, lo, hi)
            ft = f(t)
            neg = ft < 0
            # Illinois: halve the retained endpoint's value when the same side is kept twice
            lo_n, flo_n = jnp.where(neg, t, lo), jnp.where(neg, ft, jnp.where(side == 1, 0.5 * flo, flo))
            hi_n, fhi_n = jnp.where(neg, hi, t), jnp.where(neg, jnp.where(side == -1, 0.5 * fhi, fhi), ft)
            side_n = jnp.where(neg, -1, 1)
            return lo_n, hi_n, flo_n, fhi_n, side_n
        lo, hi, flo, fhi, _ = jax.lax.fori_loop(0, n_it, it, (lo, hi, flo, fhi, jnp.zeros(x0.shape[0], jnp.int32)))
        den = fhi - flo
        return jnp.clip(jnp.where(jnp.abs(den) > 0, lo - flo * (hi - lo) / jnp.where(jnp.abs(den) > 0, den, 1), 0.5 * (lo + hi)), lo, hi)
    return illinois


tb = bisect(x0, x1)
f0, f1 = f_of(jnp.zeros(n, DT)), f_of(jnp.ones(n, DT))
cross = onp.asarray((f0 < 0) & (f1 >= 0))
print(f"crossing particles in this bracket: {cross.sum()} of {n}")
for n_it in (4, 6, 8):
    fn = make_illinois(n_it)
    ti = fn(x0, x1)
    jax.block_until_ready(ti)
    t = time.time()
    for _ in range(5):
        ti = fn(x0, x1)
    jax.block_until_ready(ti)
    dt_ = (time.time() - t) / 5
    err = onp.abs(onp.asarray(ti) - onp.asarray(tb))[cross]
    res = onp.abs(onp.asarray(f_of(ti)))[cross]
    resb = onp.abs(onp.asarray(f_of(tb)))[cross]
    print(f"Illinois {n_it} it: {dt_ * 1e3:.1f} ms per call; |t - t_bisect| max {err.max():.2e} median {onp.median(err):.2e}; "
          f"|f| max {res.max():.2e} (bisection {resb.max():.2e}) Mpc/h")
