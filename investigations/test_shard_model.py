"""Gate for the slab-sharded model (shard.py + lightcone_hmc_mosaic.build(frame=SlabFrame)): on every rank,
the sharded forward (galaxy field), gradient and delta_L on the rank's own x-slab must equal the same slab of
the global (whole-box) model evaluated on the same noise and cotangent. One process: the slab is the whole
box with a periodic halo. N processes (LH_DIST=1): each rank owns NX/N cells of whole chunk columns.
    python test_shard_model.py C B            (LH_NCH, LH_IC=fftfree)
"""
import os, sys
os.environ["LH_IC"] = "fftfree"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as onp
from hyppm.lightcone import lightcone_hmc_mosaic as LH
from hyppm.lightcone import dist as DI
from hyppm.lightcone import shard as SH
from hyppm.ic import fftfree_ic_chunked as FIC
import jax, jax.numpy as jnp


def main(C, B):
    Mg = LH.build(C, B)                                    # global frame (round-robin across ranks if LH_DIST)
    shape = Mg["shape"]
    P, r = DI.NPROC, DI.RANK
    nx = shape[0] // P
    H = FIC.E1 + FIC.HF
    Ms = LH.build(C, B, frame=SH.SlabFrame(shape, r * nx, nx, H))
    jax.config.update("jax_default_device", jax.local_devices(backend="cpu")[0])
    eps = onp.asarray(jax.random.normal(jax.random.PRNGKey(0), shape, LH.DT))
    tgt = onp.asarray(jax.random.normal(jax.random.PRNGKey(1), shape, LH.DT))
    sl = slice(r * nx, (r + 1) * nx)
    gg, mg, cg = Mg["forward"](jnp.asarray(eps), keep=True)
    geg = onp.asarray(Mg["grad_through"](jnp.asarray(eps), jnp.asarray(tgt), cg))
    dLg = onp.asarray(Mg["last_dL"]())
    gs, ms, cs = Ms["forward"](jnp.asarray(eps[sl]), keep=True)
    ges = onp.asarray(Ms["grad_through"](jnp.asarray(eps[sl]), jnp.asarray(tgt[sl]), cs))
    dLs = onp.asarray(Ms["last_dL"]())
    rel = lambda a, b: float(onp.abs(onp.asarray(a) - onp.asarray(b)).max() / onp.abs(onp.asarray(b)).max())
    print(f"[rank {r}/{P}] slab x [{r * nx}, {(r + 1) * nx}): galaxy {rel(gs, onp.asarray(gg)[sl]):.2e}  matter "
          f"{rel(ms, onp.asarray(mg)[sl]):.2e}  gradient {rel(ges, geg[sl]):.2e}  delta_L {rel(dLs, dLg[sl]):.2e}  "
          f"(max |diff| / max |global|)", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))
