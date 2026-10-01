"""Efficiency check for a single chunk at the ORIGINAL buffer_width_test.py convention
(RES_SUPER=256, BOXSIZE_SUPER=2000, dx=7.8125, RES_SUB_CORE=128, buffer=100 Mpc/h) -- the
"128^3 chunk" scale the user asked about, distinct from this session's own res_super=512 scans.
Times `checkpointed_multi_chunk.run_open_buffered_subbox_general_checkpointed` (this session's
current, memory/chunk_size-aware version, called with defaults so it's IDENTICAL in behavior to
the pre-session version) against the plain, un-checkpointed
`multi_chunk_tiling.run_open_buffered_subbox_general` (never touched this session), to see whether
either is unexpectedly slow relative to the "should take seconds" expectation for a single-digit-
million-particle local N-body dynamics run.
"""
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp

import buffer_width_test as bwt
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
from multi_chunk_tiling import run_open_buffered_subbox_general

BUF_MPC = 100.0
BUF_CELLS = int(round(BUF_MPC / bwt.DX))
lo, hi = bwt.LO_CORE, bwt.HI_CORE
lo_b, hi_b = lo - BUF_CELLS, hi + BUF_CELLS

print(f"RES_SUPER={bwt.RES_SUPER} BOXSIZE_SUPER={bwt.BOXSIZE_SUPER} DX={bwt.DX:.4f} "
     f"RES_SUB_CORE={bwt.RES_SUB_CORE} BUF_CELLS={BUF_CELLS} res_local={hi_b-lo_b}")

t0 = time.time()
cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = bwt.build_super_box()
q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = (jax.block_until_ready(q_grid),
                                                jax.block_until_ready(grad_phi_ini_grid),
                                                jax.block_until_ready(grad_inv_mu2_grid))
print(f"IC build: {time.time()-t0:.2f}s")

# Warm-up / compile pass (excluded from the timed comparison -- first call always pays XLA
# tracing+compilation cost; a real production loop over many chunks amortizes this once).
t0 = time.time()
out_warm = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b,
    use_checkpoint=True)
jax.block_until_ready(out_warm[0])
print(f"checkpointed (warm-up / first call, includes JIT trace+compile): {time.time()-t0:.2f}s")

t0 = time.time()
out_ckpt = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b,
    use_checkpoint=True)
jax.block_until_ready(out_ckpt[0])
print(f"checkpointed (second call, warm): {time.time()-t0:.2f}s  n_part_local={out_ckpt[1]}")

t0 = time.time()
out_plain = run_open_buffered_subbox_general(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b)
jax.block_until_ready(out_plain[0])
print(f"plain non-checkpointed (first call, includes trace+compile): {time.time()-t0:.2f}s")

t0 = time.time()
out_plain2 = run_open_buffered_subbox_general(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_b, hi_b, lo_b, hi_b, lo_b, hi_b)
jax.block_until_ready(out_plain2[0])
print(f"plain non-checkpointed (second call, warm): {time.time()-t0:.2f}s")
