"""The deposit at production scale: 1 Gpc/h, RES=512, 134.2M particles, float64.

`profile_gpc_res512.py` found the whole deposit stage is where RES=512 stops working, in three
distinct places, and this script measures each after the fix:

  * DISCO-DJ's own `scatter` VJP materialises `f64[n, 27, 3]` -- 87 GiB at this particle count.
    Its gradient does not run at all, at any chunk_size, because that array is built before any
    chunked loop.
  * `deposit_plain`'s gradient fails for the same reason.
  * `deposit_los_svd_multi`'s FORWARD failed too, but for a different reason worth separating:
    six full-length float64 channel weight vectors plus their `jnp.stack` (12.8 GiB), which the
    `chunk` argument structurally could not bound. Fixed by building each chunk's channel
    weights inside the chunk loop (`scatter_multi_flat`'s callable-weights form).
"""
import gc
import os
import time

import numpy as onp
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from discodj.core.scatter_and_gather import scatter
from hyppm.paint import build_los_svd_basis, deposit_los_svd_multi, deposit_plain
from hyppm.paint_scatter import scatter_multi_flat

RES = int(os.environ.get("DEP_RES", 512))
BOX = float(os.environ.get("DEP_BOX", 1000.0))
CHUNK = int(os.environ.get("DEP_CHUNK", 2_000_000))
N = RES ** 3


def run(lbl, f, args, grad=True):
    rec = [lbl, None, None, ""]
    try:
        jf = jax.jit(f)
        r = jf(*args); jax.block_until_ready(r)
        t0 = time.time(); r = jf(*args); jax.block_until_ready(r)
        rec[1] = time.time() - t0
        del r
    except Exception as e:
        rec[3] = f"fwd {type(e).__name__}: {str(e).splitlines()[0][:90]}"
        print(f"  {lbl:44s} fwd    ---   grad    ---   {rec[3]}", flush=True); return rec
    if grad:
        try:
            g = jax.jit(jax.grad(lambda *a: jnp.sum(f(*a) ** 2)))
            r = g(*args); jax.block_until_ready(r)
            t0 = time.time(); r = g(*args); jax.block_until_ready(r)
            rec[2] = time.time() - t0
            del r
        except Exception as e:
            rec[3] = f"grad {type(e).__name__}: {str(e).splitlines()[0][:90]}"
    gc.collect()
    gs = f"{rec[2]:6.3f}s" if rec[2] else "   ---  "
    print(f"  {lbl:44s} fwd {rec[1]:6.3f}s  grad {gs}  {rec[3]}", flush=True)
    return rec


def main():
    dx = BOX / RES
    print(f"=== deposit at BOX={BOX:.0f}, RES={RES} ({N/1e6:.1f}M particles), float64, "
          f"chunk={CHUNK/1e6:g}M ===\n")
    rng = onp.random.default_rng(0)
    pos = jnp.asarray(rng.uniform(0.0, BOX, size=(N, 3)))
    w = jnp.asarray(rng.uniform(0.5, 1.5, size=(N, 1)))
    sig = jnp.asarray(rng.uniform(1.0, 12.0, size=N))
    basis = build_los_svd_basis(onp.asarray(sig[:200_000]), dx, n_cells=20, n_modes=5)

    run("DISCO-DJ scatter (1 channel)",
        lambda p, ww: scatter(jnp.zeros((RES,) * 3), p, N, RES, BOX, dtype_num=64, worder=3,
                              weight=ww), (pos, w))
    run("deposit_plain (DISCO-DJ, real space)",
        lambda p, ww: deposit_plain(p, ww, RES, BOX, worder=3), (pos, w))
    run(f"scatter_multi_flat 1ch (chunk {CHUNK/1e6:g}M)",
        lambda p, ww: scatter_multi_flat(p, ww, RES, BOX, chunk=CHUNK)[0], (pos, w))
    run(f"scatter_multi_flat 6ch (chunk {CHUNK/1e6:g}M)",
        lambda p, ww: scatter_multi_flat(p, jnp.repeat(ww, 6, axis=1), RES, BOX,
                                         chunk=CHUNK)[0], (pos, w))
    run(f"deposit svd5m, RSD (chunk {CHUNK/1e6:g}M)",
        lambda p, ww: deposit_los_svd_multi(p, ww, sig, RES, BOX, basis, chunk=CHUNK),
        (pos, w))


if __name__ == "__main__":
    main()
