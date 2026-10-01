"""Is the chunk's substep loop worth converting to float32, and how much of the chunk IS it?

`chunk_cost_2gpc.py` found the whole-chunk float32 attempt silently produced a float64 result --
promotion somewhere inside `run_chunk` (the failure mode this project has already documented twice:
a numpy float64 scalar entering a float32 computation). Before chasing those promotions through the
production path, measure the ceiling: time the substep recursion ITSELF -- the open-boundary
Laplacian plus the damped-leapfrog update, which is what the loop executes thousands of times --
at float64 and float32 on the real mesh size.

If float32 is ~2x here, the loop is bandwidth-bound and chasing the promotions pays. If it is ~1x,
the loop is latency- or launch-bound and float32 buys nothing, which is what the monolithic path
measured (for a different reason: there scatter/gather dominated).

usage: python chunk_substep_kernel_bench.py [RES_LOCAL] [N_SUBSTEP]
"""
import sys
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.operators import apply_laplacian_open_xyz


def bench(res, m, dtype):
    dx, deta, cs, tau = 1.953125, 0.5, 1.0, 0.01
    key = jax.random.PRNGKey(0)
    phi = jax.random.normal(key, (res,) * 3, dtype=dtype)
    phi_prev = phi * dtype(0.999)
    src = jax.random.normal(jax.random.PRNGKey(1), (res,) * 3, dtype=dtype)
    g = {k: jnp.zeros((res, res), dtype=dtype) for k in
         ("x_lo", "x_hi", "y_lo", "y_hi", "z_lo", "z_hi")}
    dxd, detad, taud = dtype(dx), dtype(deta), dtype(tau)
    csd = dtype(cs)

    def body(carry, _):
        p, pp = carry
        lphi = apply_laplacian_open_xyz(p, dxd, g)
        num = (dtype(2.0) * p - (dtype(1.0) - dtype(0.5) * taud * detad) * pp
               + csd ** 2 * detad ** 2 * (lphi - src))
        return (num / (dtype(1.0) + dtype(0.5) * taud * detad), p), None

    @jax.jit
    def run(p, pp):
        (a, b), _ = jax.lax.scan(body, (p, pp), None, length=m)
        return a

    out = run(phi, phi_prev); out.block_until_ready()
    assert out.dtype == dtype, f"PROMOTED: got {out.dtype}, wanted {dtype}"
    t0 = time.time()
    out = run(phi, phi_prev); out.block_until_ready()
    return time.time() - t0


def main():
    res = int(sys.argv[1]) if len(sys.argv) > 1 else 308
    m = int(sys.argv[2]) if len(sys.argv) > 2 else 500
    print(f"  substep recursion on {res}^3, {m} substeps")
    for dtype, name in ((jnp.float64, "float64"), (jnp.float32, "float32")):
        try:
            t = bench(res, m, dtype)
            cells = res ** 3 * m
            print(f"    {name}: {t:7.3f} s   {cells / t / 1e9:8.2f} Gcell-substeps/s"
                  f"   {t / m * 1e3:7.3f} ms/substep")
        except AssertionError as e:
            print(f"    {name}: {e}")


if __name__ == "__main__":
    main()
