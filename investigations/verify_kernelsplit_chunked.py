"""Correctness check for `kernelsplit_chunked.py`'s chunk_size-threaded duplicates -- must match
the original, unchunked `hyppm.kernelsplit` functions to near machine precision at every tested
chunk_size, exactly as `verify_run_no_split_chunked.py` did for the analogous `run_no_split`
duplicate.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

from hyppm import kernelsplit
from kernelsplit_chunked import long_range_force_matched_chunked, short_range_acceleration_chunked

RES = 48
BOXSIZE = 300.0
DX = BOXSIZE / RES
MU = 1.0 / (4.0 * DX)
N_PART = RES ** 3

rng = onp.random.default_rng(0)
delta = jnp.asarray(rng.normal(size=(RES, RES, RES)))
pos = jnp.asarray(rng.uniform(0, BOXSIZE, size=(N_PART, 3)))
phi_short = jnp.asarray(rng.normal(size=(RES, RES, RES)))

A_long_ref = kernelsplit.long_range_force_matched(delta, BOXSIZE, DX, MU, pos, RES, N_PART)
A_short_ref = kernelsplit.short_range_acceleration(phi_short, pos, DX, BOXSIZE, RES)

all_ok = True
for cs in [None, N_PART // 4, N_PART // 16]:
    A_long = long_range_force_matched_chunked(delta, BOXSIZE, DX, MU, pos, RES, N_PART, chunk_size=cs)
    A_short = short_range_acceleration_chunked(phi_short, pos, DX, BOXSIZE, RES, chunk_size=cs)
    rel_long = float(jnp.linalg.norm(A_long - A_long_ref) / jnp.linalg.norm(A_long_ref))
    rel_short = float(jnp.linalg.norm(A_short - A_short_ref) / jnp.linalg.norm(A_short_ref))
    ok = rel_long < 1e-10 and rel_short < 1e-10
    all_ok &= ok
    print(f"chunk_size={str(cs):>8}: rel_long={rel_long:.3e}  rel_short={rel_short:.3e}  "
         f"{'OK' if ok else 'MISMATCH'}")

print("PASS -- chunked kernelsplit functions match originals to near machine precision" if all_ok
     else "FAIL -- DO NOT TRUST kernelsplit_chunked.py")
