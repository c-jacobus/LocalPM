"""Profile the TSC deposit, which is where the operator-building cost actually lives.

The current `hs_s2_headtohead.deposit` loops 256 times in Python over particle batches, and each
call RETURNS A NEW FULL MESH. At RES=512 in float64 that is 1.07 GiB read and written per call,
so the loop moves ~550 GiB of MESH traffic for a job whose PARTICLE traffic is ~33 GiB -- the
batching converts an O(N_particles) operation into O(N_batches x mesh). DISCO-DJ's own
`chunk_size` instead chunks INSIDE the call with a `lax.scan` accumulating into the SAME mesh,
which is the operation that was wanted.

Measured here, not argued: the current loop, one unbatched call, and one call with `chunk_size`
set, at float64 and float32, against a bandwidth roofline. Correctness is checked against the
current implementation before any timing is believed.
"""
import os
import sys
import time

import numpy as onp
import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
from discodj.core.scatter_and_gather import scatter

RES = hc.RES_PARTICLE
BOX = hc.BOXSIZE
N = RES ** 3
WORDER = hc.WORDER
A100_BW = 1555e9          # A100-40GB HBM2e peak, bytes/s


def log(m):
    print(m, flush=True)


def timeit(fn, n_rep=3):
    fn()                                   # warm: compile + allocator
    ts = []
    for _ in range(n_rep):
        t = time.perf_counter()
        r = fn()
        r.block_until_ready() if hasattr(r, "block_until_ready") else None
        ts.append(time.perf_counter() - t)
    return min(ts)


def main():
    log(f"=== deposit profile: RES={RES}, N={N:,}, worder={WORDER} ===")
    rng = onp.random.default_rng(0)
    pos = (rng.random((N, 3)) * BOX).astype(onp.float64)
    w = rng.random(N).astype(onp.float64)

    # ---- roofline ----
    nb = (WORDER + 1) ** 3
    per_part = 3 * 8 + 8 + nb * 8 * 2       # read pos+weight, read-modify-write nb cells
    log(f"[roofline] {nb} cells/particle, ~{per_part} B/particle -> "
        f"{per_part*N/2**30:.1f} GiB, {per_part*N/A100_BW*1e3:.1f} ms at {A100_BW/1e12:.2f} TB/s")

    posj = jnp.asarray(pos)
    wj = jnp.asarray(w.reshape(-1, 1))

    # ---- A: the current implementation ----
    BATCH = RES ** 2 * 2
    def cur():
        mesh = jnp.zeros((RES,) * 3, dtype=jnp.float64)
        for lo in range(0, N, BATCH):
            hi = min(lo + BATCH, N)
            mesh = scatter(mesh, posj[lo:hi], hi - lo, RES, BOX, dtype_num=64,
                           worder=WORDER, weight=wj[lo:hi])
        return mesh
    t_cur = timeit(cur, 2)
    ref = onp.asarray(cur())
    log(f"\n[A] current: {N//BATCH} Python batches of {BATCH:,}   {t_cur:.3f} s"
        f"   ({t_cur/(per_part*N/A100_BW):.0f}x roofline)")
    mesh_traffic = (N // BATCH) * RES ** 3 * 8 * 2 / 2**30
    log(f"    mesh traffic implied by the loop: {mesh_traffic:.0f} GiB "
        f"(vs {per_part*N/2**30:.1f} GiB of particle traffic)")

    # ---- B: one call, internally chunked ----
    for cs in (None, N // 4, N // 16, RES ** 2 * 8):
        try:
            def one(cs=cs):
                return scatter(jnp.zeros((RES,) * 3, dtype=jnp.float64), posj, N, RES, BOX,
                               dtype_num=64, worder=WORDER, weight=wj, chunk_size=cs)
            out = onp.asarray(one())
            err = float(onp.max(onp.abs(out - ref)) / max(onp.max(onp.abs(ref)), 1e-30))
            t = timeit(one, 3)
            log(f"[B] chunk_size={str(cs):>12s}: {t:.3f} s   {t_cur/t:>5.1f}x vs current"
                f"   ({t/(per_part*N/A100_BW):.0f}x roofline)   max rel err vs current {err:.2e}")
            del out
        except Exception as e:
            log(f"[B] chunk_size={str(cs):>12s}: FAILED -- {type(e).__name__}: {str(e)[:90]}")

    # ---- C: float32 ----
    posf = jnp.asarray(pos, dtype=jnp.float32)
    wf = jnp.asarray(w.reshape(-1, 1), dtype=jnp.float32)
    for cs in (None, N // 16):
        try:
            def one32(cs=cs):
                return scatter(jnp.zeros((RES,) * 3, dtype=jnp.float32), posf, N, RES, BOX,
                               dtype_num=32, worder=WORDER, weight=wf, chunk_size=cs)
            out = onp.asarray(one32())
            err = float(onp.max(onp.abs(out - ref)) / max(onp.max(onp.abs(ref)), 1e-30))
            t = timeit(one32, 3)
            log(f"[C] float32 chunk_size={str(cs):>12s}: {t:.3f} s   {t_cur/t:>5.1f}x vs current"
                f"   max rel err vs float64 {err:.2e}")
            del out
        except Exception as e:
            log(f"[C] float32 chunk_size={str(cs):>12s}: FAILED -- {type(e).__name__}: "
                f"{str(e)[:90]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
