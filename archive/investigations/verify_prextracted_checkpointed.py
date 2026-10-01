"""Correctness check for `run_open_buffered_subbox_prextracted_checkpointed` (this session):
confirms the pre-extracted/pre-flattened entry point matches the grid-shaped entry point
(`run_open_buffered_subbox_general_checkpointed`, already verified against its independent
non-checkpointed sibling in `verify_checkpointed_chunked_edit.py`) exactly, at a small resolution
where both run easily.
"""
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
from discodj import DiscoDJ
from hyppm import forcesplit
from multi_chunk_tiling import extract_cube_general
from checkpointed_multi_chunk import (
    run_open_buffered_subbox_general_checkpointed,
    run_open_buffered_subbox_prextracted_checkpointed,
)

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
lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = lo - BUF, hi + BUF, lo - BUF, hi + BUF, lo - BUF, hi + BUF

pos_ref, n_part_ref, boxsize_ref, res_ref = run_open_buffered_subbox_general_checkpointed(
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z,
    use_checkpoint=True)
pos_ref = onp.asarray(pos_ref)
print(f"grid-shaped entry point: pos norm={onp.linalg.norm(pos_ref):.6f}  n_part={n_part_ref}  res={res_ref}")

# Caller-side extraction + flattening, exactly the pattern `run_config`'s `free_ic_during_chunks`
# branch will use.
q_local, grad_phi_ini_local, grad_inv_mu2_local = extract_cube_general(
    q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x, hi_x, lo_y, hi_y, lo_z, hi_z)
res_local = hi_x - lo_x
q_full_flat = q_grid.reshape(-1, 3)
gp_full_flat = grad_phi_ini_grid.reshape(-1, 3)
gm_full_flat = grad_inv_mu2_grid.reshape(-1, 3)

n_part_full = bwt.RES_SUPER ** 3  # 110592 = 2^12*27
n_part_local_here = res_local ** 3  # 32^3 = 2^15
all_ok = True
for csl, csf in [(None, None), (n_part_local_here // 4, n_part_full // 4), (4096, 6912)]:
    pos_c, n_part_c, boxsize_c, res_c = run_open_buffered_subbox_prextracted_checkpointed(
        cosmo, q_local, grad_phi_ini_local, grad_inv_mu2_local,
        q_full_flat, gp_full_flat, gm_full_flat, res_local, bwt.RES_SUPER,
        lo_x, hi_x, lo_y, hi_y, lo_z, hi_z, use_checkpoint=True,
        chunk_size_local=csl, chunk_size_full=csf)
    pos_c = onp.asarray(pos_c)
    rel = onp.linalg.norm(pos_c - pos_ref) / onp.linalg.norm(pos_ref)
    ok = rel < 1e-10 and n_part_c == n_part_ref and res_c == res_ref
    all_ok &= ok
    print(f"chunk_size_local={str(csl):>8} chunk_size_full={str(csf):>8}: rel_pos_diff={rel:.3e}  "
         f"{'OK' if ok else 'MISMATCH'}")

print("PREEXTRACTED ENTRY POINT MATCHES GRID-SHAPED ENTRY POINT" if all_ok else
     "MISMATCH DETECTED -- DO NOT TRUST run_open_buffered_subbox_prextracted_checkpointed")
