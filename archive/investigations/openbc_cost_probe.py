"""Where does `hyppm.chunked.run_chunk`'s cost go when it is used as an INFERENCE forward model?

`chunk_infer_openbc.py` runs, but one gradient evaluation at `RES=128` takes `~290 s` against
`~4 s` for the buffered-periodic patch at the same resolution -- a factor `~70`. That is the
difference between a usable inference loop and an unusable one, so it is worth attributing rather
than guessing. Four candidates, each isolated by running the same chunk with one thing changed:

  1. `warmstart_step0` -- 1000 extra open-BC relaxation substeps at step 0, which the lightcone
     work added to kill a BC-type-transition transient. Pure additional substeps.
  2. the per-step ghost channel -- a scatter of the decimated 2LPT particle set plus an FFT
     Poisson solve on the ghost mesh, once per BullFrog step, which the periodic patch does not do
     at all.
  3. `shell_width` -- the particle-inflow BC, which evaluates a 2LPT prediction every step.
  4. everything else -- float64 throughout (the periodic patch runs float32), DISCO-DJ's
     `scatter`/`gather` instead of the project's fused scanned primitives, and the fact that
     `run_chunk` cannot be `jax.jit`-wrapped at all, so none of it fuses.

Usage: OCP_RES=128 python3 openbc_cost_probe.py
"""
import os
import time

import numpy as onp

RES_G = int(os.environ.get("OCP_RES", 128))
os.environ.setdefault("CO_RES", str(RES_G))
os.environ.setdefault("CO_BUF", os.environ.get("OCP_BUF", "16"))
os.environ.setdefault("CO_NP", os.environ.get("OCP_NP", "8"))

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

from hyppm.inference import heft_common as hc
import chunk_infer_openbc as OB
import chunk_infer_globalpsi as GP
from discodj import DiscoDJ


def timeit(fn, *args, n=1):
    jax.block_until_ready(fn(*args))          # compile / warm up, not timed
    t0 = time.time()
    for _ in range(n):
        jax.block_until_ready(fn(*args))
    return (time.time() - t0) / n


def main():
    cosmo = (DiscoDJ(dim=3, res=4, boxsize=OB.BOX, cosmo=hc.QUIJOTE_COSMO_KWARGS,
                     precision="double").with_timetables()).cosmo
    _d = onp.load(OB.CACHE / f"dL_true_{RES_G}.npy")
    dL = jnp.asarray(_d * (0.05 / onp.std(_d)))
    del _d
    o = OB.chunk_origins()[0]
    q_loc, q_gh = OB.q_local_flat(), OB.q_ghost_flat()
    P, W, G = OB.global_pieces(dL)
    p_patch, w_patch = OB.extract(P, o), OB.extract(W, o)
    print(f"=== open-BC cost attribution, {RES_G}^3 / 1 Gpc, one chunk "
          f"({OB.NL}^3 patch, ghost {OB.RES_GH}^3), N_P={OB.N_P} ===", flush=True)

    rows = []
    for label, ws0, shell in (("run_chunk, production defaults", OB.WS0, OB.SHELL),
                              ("  - warmstart_step0 = 0", 0, OB.SHELL),
                              ("  - inflow BC off (shell_width=0)", OB.WS0, 0),
                              ("  - both off", 0, 0)):
        OB.WS0, OB.SHELL = ws0, shell
        f = lambda p, w, g: OB._core(cosmo, o, q_loc, q_gh, p, w, g)
        t = timeit(f, p_patch, w_patch, G)
        rows.append((label, t))
        print(f"    {label:36s} forward {t:8.2f} s", flush=True)

    # the periodic-patch forward at the same resolution, for scale
    fwd_gp = jax.jit(GP.make_patch_dynamics(cosmo))
    Pg, Wg = GP.global_pieces(dL)
    t_gp = timeit(fwd_gp, GP.extract(Pg, o), GP.extract(Wg, o), n=3)
    print(f"    {'buffered-periodic patch (jitted, fp32)':36s} forward {t_gp:8.2f} s", flush=True)
    print(f"\n    open-BC / periodic forward ratio = {rows[0][1] / max(t_gp, 1e-9):.1f}x",
          flush=True)
    print(f"    warm-start share  = {(rows[0][1]-rows[1][1])/max(rows[0][1],1e-9)*100:5.1f}%",
          flush=True)
    print(f"    inflow-BC share   = {(rows[0][1]-rows[2][1])/max(rows[0][1],1e-9)*100:5.1f}%",
          flush=True)
    print(f"    remainder (ghost solve, fp64, no jit) = "
          f"{rows[3][1]/max(rows[0][1],1e-9)*100:5.1f}% of the default cost", flush=True)


if __name__ == "__main__":
    main()
