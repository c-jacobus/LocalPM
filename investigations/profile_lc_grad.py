"""Where does a sharded lightcone gradient spend its time? (LH_PROF=1 section timers, prof.py)

Builds the lightcone_map_sharded model (one rank, SlabFrame) at the production config and times
forward / grad_through twice (the second pass warm), plus the driver-level pieces above the model
(distributed rfft / irfft, the shell diagnostics).

    LH_PROF=1 LH_NCH=6 LH_NZ=1 python profile_lc_grad.py 256 32
"""
import os
import sys
import time

import numpy as onp

os.environ["LH_IC"] = "fftfree"
os.environ.setdefault("LH_RECOMPUTE", "1")
os.environ["LH_PROF"] = "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
from hyppm.lightcone import shard as SH  # noqa: E402
from hyppm.ic import fftfree_ic_chunked as FIC  # noqa: E402
from hyppm.lightcone import prof as PF  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

DT, DX = LH.DT, LH.DX


def main(C, B, reps=2):
    t0 = time.time()
    NCH, NZA = LH.NCH, LH.NZA
    shape = (NCH * C, NCH * C, NZA * C)
    frame = SH.SlabFrame(shape, 0, shape[0], FIC.E1 + FIC.HF)
    Mdl = LH.build(C, B, 0, frame=frame)
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    FFT = SH.DistFFT(shape, shape[0])
    print(f"[prof] build {time.time() - t0:.0f}s; box {shape}, {len(Mdl['chunks'])} chunks", flush=True)
    rng = onp.random.default_rng(1)
    e = rng.standard_normal(shape, dtype=onp.float32)
    for rep in range(reps):
        PF.clear()
        t = time.time()
        g, m, cache = Mdl["forward"](jnp.asarray(e), keep=True)
        jax.block_until_ready(g)
        tf = time.time() - t
        PF.report(title=f"rep {rep} FORWARD ({tf:.1f}s wall)")
        PF.clear()
        gct = jnp.asarray(rng.standard_normal(shape, dtype=onp.float32) * 1e-3)
        t = time.time()
        ge = Mdl["grad_through"](jnp.asarray(e), gct, cache)
        jax.block_until_ready(ge)
        tb = time.time() - t
        PF.report(title=f"rep {rep} GRAD_THROUGH ({tb:.1f}s wall)")
        if os.environ.get("PROF_SAVE") and rep == 0:
            onp.savez(os.environ["PROF_SAVE"], g=onp.asarray(g), m=onp.asarray(m), ge=onp.asarray(ge),
                      dL=onp.asarray(Mdl["last_dL"]()))
        del cache, ge
        t = time.time()
        X = FFT.rf(g)
        jax.block_until_ready(X)
        t1 = time.time()
        y = FFT.irf(X)
        jax.block_until_ready(y)
        t2 = time.time()
        s = float(jnp.sum(jnp.abs(X) ** 2, dtype=jnp.float64))
        t3 = time.time()
        z = jnp.asarray(e) * 2.0 + gct
        jax.block_until_ready(z)
        t4 = time.time()
        print(f"[prof] rep {rep}: rf {t1 - t:.1f}s irf {t2 - t1:.1f}s |X|^2 sum (CPU) {t3 - t2:.1f}s "
              f"axpy on CPU {t4 - t3:.2f}s  (total so far {time.time() - t0:.0f}s)", flush=True)
        del X, y, z, g, m


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]), int(os.environ.get("PROF_REPS", 2)))
