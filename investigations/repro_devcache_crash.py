"""Repro of the default-LH_DEVCACHE crash (2026-11-21): forward(keep=True) -> grad_through -> forward(keep=True) dies with
CUDA_ERROR_ILLEGAL_ADDRESS in the default device-cache mode (LH_DEVCACHE=lite works).  python repro_devcache_crash.py"""
import os
os.environ.setdefault("LH_NCH", "1"); os.environ.setdefault("LH_NDEV", "1"); os.environ.setdefault("LH_TRACER", "none")
os.environ.setdefault("CH_GHOST", "16")
from hyppm.lightcone import lightcone_hmc_mosaic as LH  # noqa: E402
import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
Mdl = LH.build(int(os.environ.get("RC", 128)), 16)
e = jax.random.normal(jax.random.PRNGKey(0), Mdl["shape"], LH.DT)
if os.environ.get("RC_NOKEEP_FIRST", "1") == "1":        # the HMC script's sequence: a forward WITHOUT keep first
    jax.block_until_ready(Mdl["forward"](e)[0])
for it in range(3):
    out, m, cache = Mdl["forward"](e, keep=True)
    jax.block_until_ready(out)
    ct = jax.random.normal(jax.random.PRNGKey(1 + it), out.shape, out.dtype)
    g = Mdl["grad_through"](e, ct, cache)
    jax.block_until_ready(g)
    del cache
    print(f"iteration {it}: ok, |g| {float(jnp.linalg.norm(g)):.4e}", flush=True)
    e = e + 1e-3 * g / jnp.linalg.norm(g)
print("REPRO PASS", os.environ.get("LH_DEVCACHE", "default"), flush=True)
