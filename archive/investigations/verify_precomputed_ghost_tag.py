"""Correctness check for this session's `precomputed_ghost_tag` speed optimization
(`checkpointed_multi_chunk.py` / `build_2lpt_ghost_history.py`): the cached-2LPT-ghost path must
reproduce the DEFAULT (recompute-every-chunk) path to near machine precision -- it is meant to be
a pure caching/restructuring change, not a numerics change. Same small-scale pattern as
`verify_checkpointed_chunked_edit.py`.
"""
import shutil
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
from discodj import DiscoDJ
from hyppm import forcesplit
from checkpointed_multi_chunk import run_open_buffered_subbox_general_checkpointed
import build_2lpt_ghost_history

bwt.RES_SUPER = 48
bwt.BOXSIZE_SUPER = 300.0
bwt.RES_SUB_CORE = 24
bwt.DX = bwt.BOXSIZE_SUPER / bwt.RES_SUPER
bwt.LO_CORE = (bwt.RES_SUPER - bwt.RES_SUB_CORE) // 2
bwt.HI_CORE = bwt.LO_CORE + bwt.RES_SUB_CORE
bwt.A_INI = 1.0 / 11
bwt.A_END = 1.0
bwt.N_P = 4
bwt.CS = 1.0
K_F = 2 * onp.pi / bwt.BOXSIZE_SUPER
bwt.TAU = 2 * bwt.CS * K_F

dj = DiscoDJ(dim=3, res=bwt.RES_SUPER, boxsize=bwt.BOXSIZE_SUPER, cosmo=bwt.COSMO_KWARGS, precision="double")
dj = (dj.with_timetables()
        .with_linear_ps(transfer_function="Eisenstein-Hu")
        .with_ics(white_noise_space="real", seed=0, convert_to_numpy=False)
        .with_lpt(n_order=2, exact_growth=True, convert_to_numpy=False))
cosmo = dj.cosmo
q_grid = jnp.asarray(dj.q)
grad_phi_ini_grid, grad_inv_mu2_grid = forcesplit.extract_kernels(dj._lpt.psi)
if q_grid.ndim == 2:
    q_grid = q_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    grad_phi_ini_grid = grad_phi_ini_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)
    grad_inv_mu2_grid = grad_inv_mu2_grid.reshape(bwt.RES_SUPER, bwt.RES_SUPER, bwt.RES_SUPER, 3)

BUF = 4
lo, hi = bwt.LO_CORE, bwt.HI_CORE

pos_ref, n_part_ref, boxsize_ref, res_ref = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
    lo - BUF, hi + BUF, lo - BUF, hi + BUF, lo - BUF, hi + BUF,
    use_checkpoint=True)
pos_ref = onp.asarray(pos_ref)
print(f"default (recompute-every-call) path: pos norm={onp.linalg.norm(pos_ref):.6f}  "
     f"n_part={n_part_ref}  res={res_ref}")

test_tag = "verify_precomputed_ghost_tiny"
cache_dir = build_2lpt_ghost_history.CACHE_DIR
for n in range(bwt.N_P):
    p = cache_dir / f"phi_2lptghost_{test_tag}_step{n}.npy"
    if p.exists():
        p.unlink()

q_full_flat = q_grid.reshape(-1, 3)
gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)
build_2lpt_ghost_history.build_and_cache_2lpt_ghost_history(
    test_tag, cosmo, q_full_flat, gp_full_flat, gm_full_flat,
    bwt.BOXSIZE_SUPER, bwt.RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P)

pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid,
    lo - BUF, hi + BUF, lo - BUF, hi + BUF, lo - BUF, hi + BUF,
    use_checkpoint=True, precomputed_ghost_tag=test_tag)
pos_c = onp.asarray(pos_c)
rel = onp.linalg.norm(pos_c - pos_ref) / onp.linalg.norm(pos_ref)
ok = rel < 1e-10 and n_part_c == n_part_ref and res_c == res_ref
print(f"precomputed_ghost_tag path: rel_pos_diff={rel:.3e}  {'OK' if ok else 'MISMATCH'}")

for n in range(bwt.N_P):
    p = cache_dir / f"phi_2lptghost_{test_tag}_step{n}.npy"
    if p.exists():
        p.unlink()

print("PASS -- precomputed_ghost_tag matches default to near machine precision" if ok else
     "FAIL -- DO NOT TRUST precomputed_ghost_tag")
