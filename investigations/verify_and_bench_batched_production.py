"""Production-scale (res_super=512) verification + timing for the vmap-batched multi-chunk
dynamics (`batched_multi_chunk.py`), the main lever for the user's <30s-TOTAL-for-the-whole-box
target. Reuses the ALREADY-CACHED IC for tag "512_seed1" (no fresh 2LPT/IC generation), and the
ALREADY-CACHED 2LPT ghost history for a given buf width if present, else builds it fresh.

Two things this script must establish before the timing number means anything: (1) correctness --
compares the batched result's CORE density against the already-cached serial baseline's own core
density (tag "512_seed1" for buf=100, "512_seed1_buf150" for buf=150) to near machine precision;
(2) does batching ALL 8 chunks simultaneously fit in 40GB at this resolution, or does it need a
smaller group size (this module supports both via `GROUP_SIZE`).
"""
import gc
import sys
import time

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as onp

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
import build_2lpt_ghost_history
from batched_multi_chunk import extract_batch_to_cpu, stack_batch_to_gpu, run_batched_group
from discodj.core.scatter_and_gather import scatter

RES_SUPER = 512
BOXSIZE_SUPER = 1000.0
RES_SUB_CORE = 256
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32


def main():
    buf_mpc = float(sys.argv[1]) if len(sys.argv) > 1 else 100.0
    group_size = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    use_inner_chunking = (sys.argv[3] != "nochunk") if len(sys.argv) > 3 else True
    ic_tag = "512_seed1"
    baseline_tag = "512_seed1" if buf_mpc == 100.0 else f"512_seed1_buf{int(buf_mpc)}"
    ghost_tag = f"512_seed1_batched_ghost_buf{int(buf_mpc)}"

    dx = BOXSIZE_SUPER / RES_SUPER
    buf_cells = int(round(buf_mpc / dx))
    res_local = RES_SUB_CORE + 2 * buf_cells
    chunk_size_local = (res_local ** 2) if use_inner_chunking else None
    print(f"=== buf_mpc={buf_mpc}  buf_cells={buf_cells}  res_local={res_local}  group_size={group_size} "
         f"use_inner_chunking={use_inner_chunking} ===")

    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.RES_SUB_CORE = RES_SUB_CORE
    bwt.DX = dx

    t_setup0 = time.time()
    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(ic_tag)
    print(f"    ... IC load {time.time()-t_setup0:.1f}s")

    q_grid_cpu = onp.asarray(q_grid)
    grad_phi_ini_grid_cpu = onp.asarray(grad_phi_ini_grid)
    grad_inv_mu2_grid_cpu = onp.asarray(grad_inv_mu2_grid)
    gpu = jax.devices("gpu")[0]
    q_full_flat = jax.device_put(jnp.asarray(q_grid_cpu.reshape(-1, 3)), gpu)
    gp_full_flat = jax.device_put(jnp.asarray(grad_phi_ini_grid_cpu.reshape(-1, 3)), gpu)
    gm_full_flat = jax.device_put(jnp.asarray(grad_inv_mu2_grid_cpu.reshape(-1, 3)), gpu)

    t_ghost0 = time.time()
    build_2lpt_ghost_history.build_and_cache_2lpt_ghost_history(
        ghost_tag, cosmo, q_full_flat, gp_full_flat, gm_full_flat,
        BOXSIZE_SUPER, RES_SUPER, bwt.A_INI, bwt.A_END, bwt.N_P, chunk_size_full=CHUNK_SIZE_FULL_512)
    print(f"    ... ghost history {time.time()-t_ghost0:.1f}s")
    del q_full_flat, gp_full_flat, gm_full_flat
    gc.collect()
    jax.clear_caches()

    chunk_origins = [(ix * RES_SUB_CORE, iy * RES_SUB_CORE, iz * RES_SUB_CORE)
                     for ix in range(2) for iy in range(2) for iz in range(2)]

    t_extract0 = time.time()
    # Extract ALL 8 chunks' own local kernels to CPU FIRST (small, ~1.1GB/chunk/array on host RAM
    # is cheap), THEN free the grid-shaped GPU copies, THEN upload the batched result -- avoids
    # the grid-shaped (~9.6GB) and batched-local (~26GB for 8 chunks at res_local=358)
    # representations ever being GPU-resident simultaneously (caught this session: reproducibly
    # OOMs a 40GB A100 otherwise).
    batch_cpu = extract_batch_to_cpu(q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, chunk_origins,
                                     RES_SUB_CORE, buf_cells, RES_SUPER)
    print(f"    ... extraction to CPU {time.time()-t_extract0:.1f}s")
    del q_grid, grad_phi_ini_grid, grad_inv_mu2_grid, q_grid_cpu, grad_phi_ini_grid_cpu, grad_inv_mu2_grid_cpu
    gc.collect()
    jax.clear_caches()

    print(f"    ... total setup (excl. per-group upload) {time.time()-t_setup0:.1f}s")

    # Upload+process ONE GROUP AT A TIME -- keeping the FULL 8-chunk batch GPU-resident while also
    # slicing out and uploading a smaller group's worth reproducibly OOMs (caught directly this
    # session: group_size=4's 4.4GB psi_2lpt failure was NOT because 4 chunks alone don't fit, but
    # because the full-8-chunk batch (~26.4GB) was STILL resident alongside the group-4 slice
    # (~13.2GB), leaving ~0GB headroom for the actual computation).
    n_part_local = batch_cpu["q_local_batch"].shape[1]
    all_pos = []
    t_dyn0 = time.time()
    n_groups = (len(chunk_origins) + group_size - 1) // group_size
    for g in range(n_groups):
        origins_g = chunk_origins[g * group_size:(g + 1) * group_size]
        batch_g_cpu = {k: v[g * group_size:(g + 1) * group_size] for k, v in batch_cpu.items()}
        tu0 = time.time()
        batch_g = stack_batch_to_gpu(batch_g_cpu, gpu)
        jax.block_until_ready(batch_g["q_local_batch"])
        t_upload_g = time.time() - tu0

        tg0 = time.time()
        pos_g = run_batched_group(cosmo, batch_g, res_local, RES_SUPER, BOXSIZE_SUPER, ghost_tag,
                                  chunk_size_local=chunk_size_local, chunk_size_full=CHUNK_SIZE_FULL_512)
        jax.block_until_ready(pos_g)
        t_group = time.time() - tg0
        print(f"    ... group {g} ({len(origins_g)} chunks): upload={t_upload_g:.1f}s "
             f"compute={t_group:.1f}s")
        all_pos.append((origins_g, onp.asarray(pos_g)))
        del batch_g, pos_g
        gc.collect()
        jax.clear_caches()
    t_dyn = time.time() - t_dyn0
    print(f"=== DYNAMICS+UPLOAD TOTAL: {t_dyn:.2f}s for {len(chunk_origins)} chunks "
         f"({t_dyn/len(chunk_origins):.2f}s/chunk-equivalent) ===")

    # --- Correctness: compare CORE density against the already-cached serial baseline ---
    boxsize_local = res_local * dx
    max_rel = 0.0
    for origins_g, pos_g in all_pos:
        for i, (lo_x, lo_y, lo_z) in enumerate(origins_g):
            ix, iy, iz = lo_x // RES_SUB_CORE, lo_y // RES_SUB_CORE, lo_z // RES_SUB_CORE
            mesh_c = jnp.zeros((res_local,) * 3, dtype=jnp.float64)
            delta_c_full = onp.asarray(scatter(mesh_c, jnp.asarray(pos_g[i]), n_part_local, res_local,
                                               boxsize_local, dtype_num=64, worder=2))
            b = buf_cells
            delta_c_core = delta_c_full[b:b + RES_SUB_CORE, b:b + RES_SUB_CORE, b:b + RES_SUB_CORE]
            ref_path = mcrs.CACHE_DIR / f"chunk_{baseline_tag}_{ix}{iy}{iz}.npy"
            if not ref_path.exists():
                print(f"  chunk ({ix},{iy},{iz}): no cached reference at {ref_path}, skipping check")
                continue
            delta_ref = onp.load(ref_path)
            rel = onp.linalg.norm(delta_c_core - delta_ref) / onp.linalg.norm(delta_ref)
            max_rel = max(max_rel, rel)
            print(f"  chunk ({ix},{iy},{iz}): rel_diff vs serial baseline = {rel:.3e}")

    print(f"\nmax rel_diff across all chunks: {max_rel:.3e}  "
         f"{'PASS' if max_rel < 1e-9 else 'FAIL -- DO NOT TRUST'}")


if __name__ == "__main__":
    main()
