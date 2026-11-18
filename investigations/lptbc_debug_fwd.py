"""One forward of the mosaic with LH_LR=lptbc and LH_LR_DEBUG=1 (prints the local-vs-global diagnostics)."""
import os
from hyppm.lightcone import lightcone_hmc_mosaic as LH
import jax
C = int(os.environ.get("GATE_C", 256))
Mdl = LH.build(C, 32)
eps = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
g, m = Mdl["forward"](eps)
