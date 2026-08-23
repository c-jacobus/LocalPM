"""Direct empirical test of whether widening the buffer reduces chunk (0,1,0)'s own core-mean
bias (this session, following `diagnose_edge_decay_extrapolate.py`'s finding that the naive
analytic extrapolation is UNRELIABLE -- beyond ~dist=60 cells (~120 Mpc/h) the residual is
essentially noise, not a clean continuing exponential decay [chunk (1,0,0)'s own fit returned an
infinite decay length]). Rather than trust that extrapolation, this reruns chunk (0,1,0)'s real
dynamics at buffer=150 Mpc/h (up from the baseline's 100 Mpc/h) and directly measures whether the
core-region mean residual actually shrinks from its baseline 0.003618, by how much, cheaply (one
chunk, not the full 8-chunk assembly).
"""
import gc
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from checkpointed_multi_chunk import run_open_buffered_subbox_prextracted_checkpointed as run_chunk_prextracted
from multi_chunk_tiling import extract_cube_general, wrap_idx
from discodj.core.scatter_and_gather import scatter

TAG = "512_seed1"
RES_SUPER = 512
BOXSIZE_SUPER = 1000.0
RES_SUB_CORE = 256
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32

IX, IY, IZ = 0, 1, 0


def main():
    buf_mpc = float(sys.argv[1]) if len(sys.argv) > 1 else 150.0
    dx = BOXSIZE_SUPER / RES_SUPER
    buf_cells = int(round(buf_mpc / dx))
    res_local = RES_SUB_CORE + 2 * buf_cells
    chunk_size_local = res_local ** 2  # n_chunks=res_local, always an exact divisor
    print(f"=== buf_mpc={buf_mpc}  buf_cells={buf_cells}  res_local={res_local} "
         f"chunk_size_local={chunk_size_local} ===")

    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.RES_SUB_CORE = RES_SUB_CORE
    bwt.DX = dx

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(TAG)

    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, IX, IY, IZ)
    lo_x_b, hi_x_b = lo_x - buf_cells, hi_x + buf_cells
    lo_y_b, hi_y_b = lo_y - buf_cells, hi_y + buf_cells
    lo_z_b, hi_z_b = lo_z - buf_cells, hi_z + buf_cells

    q_l, gp_l, gm_l = extract_cube_general(
        q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b)
    q_l, gp_l, gm_l = jnp.asarray(onp.asarray(q_l)), jnp.asarray(onp.asarray(gp_l)), jnp.asarray(onp.asarray(gm_l))

    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid
    gc.collect()
    jax.clear_caches()

    gpu = jax.devices("gpu")[0]
    q_full_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
    gp_full_flat = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
    gm_full_flat = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)
    del q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.clear_caches()

    res_local_this = hi_x_b - lo_x_b
    assert res_local_this == res_local
    pos_c, n_part_c, boxsize_c, res_c = run_chunk_prextracted(
        cosmo, q_l, gp_l, gm_l, q_full_flat, gp_full_flat, gm_full_flat,
        res_local_this, RES_SUPER, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b,
        use_checkpoint=True, chunk_size_local=chunk_size_local, chunk_size_full=CHUNK_SIZE_FULL_512)

    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))

    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{TAG}.npy")
    idx_x = onp.asarray(wrap_idx(lo_x_b, hi_x_b, RES_SUPER))
    idx_y = onp.asarray(wrap_idx(lo_y_b, hi_y_b, RES_SUPER))
    idx_z = onp.asarray(wrap_idx(lo_z_b, hi_z_b, RES_SUPER))
    true_full = delta_mono[onp.ix_(idx_x, idx_y, idx_z)]

    resid = delta_c_full - true_full
    core_resid = resid[buf_cells:buf_cells + RES_SUB_CORE, buf_cells:buf_cells + RES_SUB_CORE,
                       buf_cells:buf_cells + RES_SUB_CORE]
    print(f"\n=== chunk ({IX},{IY},{IZ}) at buf={buf_mpc} Mpc/h: core-region mean residual = "
         f"{core_resid.mean():.6f}  (baseline at buf=100 Mpc/h was 0.003618) ===")


if __name__ == "__main__":
    main()
