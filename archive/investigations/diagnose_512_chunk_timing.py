"""Post-fix timing check at the actual res_super=512 scale used by this session's substep-
convergence investigation -- confirms how much the `jax.lax.scan` conversion
(`checkpointed_multi_chunk.py`, this session) speeds up the SAME single-chunk computation that
previously took ~184-195s (baseline) at this scale. Reuses the cached IC (from the prior session's
work, still on $SCRATCH) -- no LPT recompute needed.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from checkpointed_multi_chunk import run_open_buffered_subbox_prextracted_checkpointed
from multi_chunk_tiling import extract_cube_general

bwt.SEED = 1
tag = "512_seed1"
res_super = 512
res_sub_core = 256
buf_cells = 51

bwt.RES_SUPER = res_super
bwt.BOXSIZE_SUPER = mcrs.BOXSIZE_TARGET
bwt.RES_SUB_CORE = res_sub_core
bwt.DX = mcrs.BOXSIZE_TARGET / res_super
bwt.LO_CORE = (res_super - res_sub_core) // 2
bwt.HI_CORE = bwt.LO_CORE + res_sub_core

t0 = time.time()
cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(tag)
print(f"IC load: {time.time()-t0:.2f}s")

lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = 0, res_sub_core, 0, res_sub_core, 0, res_sub_core
lo_b, hi_b = lo_x - buf_cells, hi_x + buf_cells
res_local = hi_b - lo_b

import gc
import numpy as onp

q_local, gp_local, gm_local = extract_cube_general(
    q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b)
# Same duplication this session already fixed in run_config's `free_ic_during_chunks` branch:
# free the grid-shaped originals BEFORE building flat copies, so both forms are never
# simultaneously GPU-resident (this ad hoc script skipped that the first time -- OOM confirmed
# it's still load-bearing, not something to skip even for a quick diagnostic).
q_grid_cpu = onp.asarray(q_grid)
gp_grid_cpu = onp.asarray(grad_phi_ini_grid)
gm_grid_cpu = onp.asarray(grad_inv_mu2_grid)
del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
gc.collect()
jax.clear_caches()
gpu = jax.devices("gpu")[0]
q_full_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
gp_full_flat = jax.device_put(jnp.asarray(gp_grid_cpu.reshape(-1, 3)), gpu)
gm_full_flat = jax.device_put(jnp.asarray(gm_grid_cpu.reshape(-1, 3)), gpu)
del q_grid_cpu, gp_grid_cpu, gm_grid_cpu

CHUNK_SIZE_LOCAL = res_local ** 3 // 179 if (res_local ** 3) % 179 == 0 else None
CHUNK_SIZE_FULL = res_super ** 3 // 32

print(f"res_local={res_local}  chunk_size_local={CHUNK_SIZE_LOCAL}  chunk_size_full={CHUNK_SIZE_FULL}")

t0 = time.time()
out = run_open_buffered_subbox_prextracted_checkpointed(
    cosmo, q_local, gp_local, gm_local, q_full_flat, gp_full_flat, gm_full_flat,
    res_local, res_super, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b, use_checkpoint=True,
    chunk_size_local=CHUNK_SIZE_LOCAL, chunk_size_full=CHUNK_SIZE_FULL)
jax.block_until_ready(out[0])
print(f"chunk (0,0,0) at res_super=512, POST-FIX: {time.time()-t0:.2f}s "
     f"(baseline before this session's scan fix: ~184-195s)")
