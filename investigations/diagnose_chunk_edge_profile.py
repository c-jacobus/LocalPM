"""Direct look for a periodic-wraparound artifact at a chunk's own LOCAL mesh edges (this
session, following `diagnose_2lpt_vs_chunk_bias.py`'s finding that the per-chunk mean bias driving
the res_super=512 anomaly is essentially ABSENT in the bare 2LPT initial conditions
(mean|bias_2lpt|=0.00006) but ~22x LARGER after the chunk's own 6 steps of local dynamics
(mean|bias_tiled|=0.00135) -- the bias is DYNAMICAL, not an IC/2LPT-inheritance defect.

Candidate mechanism: DISCO-DJ's `scatter` deposits via `np.mod(pos, boxsize)` -- i.e. it treats
the chunk's OWN local coordinate frame as PERIODIC when building the CIC mesh. A real particle
that drifts (under 6 BullFrog steps of real dynamics) past the edge of the chunk's own core+buffer
domain would, under this convention, get WRAPPED to the OPPOSITE face of the LOCAL mesh instead of
correctly leaving the (physically open, non-periodic) domain -- injecting spurious mass at the
wrong location. This would show up as a coherent EXCESS/DEFICIT concentrated at the local mesh's
own outer edge cells, not a smooth buffer-decay profile.

Reruns a given chunk (set via IX,IY,IZ below) via the SAME production entry point used by
`run_config`, but saves the FULL (un-sliced) local mesh `delta_c_full` (358^3, core+buffer) instead
of just the 256^3 core, and compares its own outer-edge profile against the corresponding region
of the (already-cached) true monolithic reference, sliced with the SAME global-periodic-
wraparound convention (`wrap_idx`) the ghost lookups themselves use.

First run: chunk (0,1,0), the single worst offender in the leave-one-chunk-oracle test
(improvement=0.036, ~40% of the total anomaly) -- found a massive edge deficit (delta~=-0.87,
near-vacuum) decaying via buffer-decay to a small (0.0036) but coherent core residual, exactly
matching that chunk's own bias_tiled. Second run: chunk (1,0,0), the one chunk whose
leave-one-chunk-oracle improvement was ~zero, for a direct A/B comparison -- does it show a
similarly large edge deficit that simply decays MORE completely, or a smaller deficit to begin
with?
"""
import gc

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
BUF_CELLS = 51
CHUNK_SIZE_512 = 512 ** 3 // 32
RES_LOCAL_512 = RES_SUB_CORE + 2 * BUF_CELLS
CHUNK_SIZE_LOCAL_512 = RES_LOCAL_512 ** 3 // 179
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32

IX, IY, IZ = 1, 0, 0


def main():
    bwt.RES_SUPER = RES_SUPER
    bwt.BOXSIZE_SUPER = BOXSIZE_SUPER
    bwt.RES_SUB_CORE = RES_SUB_CORE
    bwt.DX = BOXSIZE_SUPER / RES_SUPER

    cosmo, q_grid, grad_phi_ini_grid, grad_inv_mu2_grid = mcrs.build_super_box_cached(TAG)

    lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = mcrs.chunk_bounds(RES_SUB_CORE, IX, IY, IZ)
    lo_x_b, hi_x_b = lo_x - BUF_CELLS, hi_x + BUF_CELLS
    lo_y_b, hi_y_b = lo_y - BUF_CELLS, hi_y + BUF_CELLS
    lo_z_b, hi_z_b = lo_z - BUF_CELLS, hi_z + BUF_CELLS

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
    pos_c, n_part_c, boxsize_c, res_c = run_chunk_prextracted(
        cosmo, q_l, gp_l, gm_l, q_full_flat, gp_full_flat, gm_full_flat,
        res_local_this, RES_SUPER, lo_x_b, hi_x_b, lo_y_b, hi_y_b, lo_z_b, hi_z_b,
        use_checkpoint=True, chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512)

    mesh_c = jnp.zeros((res_c,) * 3, dtype=jnp.float64)
    delta_c_full = onp.asarray(scatter(mesh_c, pos_c, n_part_c, res_c, boxsize_c, dtype_num=64, worder=2))
    onp.save(mcrs.CACHE_DIR / f"chunkfull_{TAG}_{IX}{IY}{IZ}.npy", delta_c_full)
    print(f"=== saved full local mesh for chunk ({IX},{IY},{IZ}): shape={delta_c_full.shape} ===")

    # Corresponding TRUE monolithic region, same global-periodic-wraparound convention as the
    # ghost lookups themselves use (wrap_idx), for an apples-to-apples edge comparison.
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{TAG}.npy")
    idx_x = onp.asarray(wrap_idx(lo_x_b, hi_x_b, RES_SUPER))
    idx_y = onp.asarray(wrap_idx(lo_y_b, hi_y_b, RES_SUPER))
    idx_z = onp.asarray(wrap_idx(lo_z_b, hi_z_b, RES_SUPER))
    true_full = delta_mono[onp.ix_(idx_x, idx_y, idx_z)]
    onp.save(mcrs.CACHE_DIR / f"chunkfull_true_{TAG}_{IX}{IY}{IZ}.npy", true_full)

    resid = delta_c_full - true_full
    n = res_c
    print(f"\n=== per-shell (distance from nearest face) mean residual, chunk ({IX},{IY},{IZ}) ===")
    ax = onp.arange(n)
    dist = onp.minimum(ax, n - 1 - ax)
    dist3 = onp.minimum(onp.minimum(dist[:, None, None] * onp.ones((1, n, n)),
                                    dist[None, :, None] * onp.ones((n, 1, n))),
                        dist[None, None, :] * onp.ones((n, n, 1)))
    for d in range(0, BUF_CELLS + 5):
        mask = dist3 == d
        if mask.sum() == 0:
            continue
        print(f"  dist={d:>3}  mean(resid)={resid[mask].mean():>10.6f}  "
             f"mean(delta_c_full)={delta_c_full[mask].mean():>10.4f}  "
             f"mean(true_full)={true_full[mask].mean():>10.4f}  n_cells={int(mask.sum())}")

    core_resid = resid[BUF_CELLS:BUF_CELLS + RES_SUB_CORE, BUF_CELLS:BUF_CELLS + RES_SUB_CORE,
                       BUF_CELLS:BUF_CELLS + RES_SUB_CORE]
    print(f"\ncore-region mean residual (should match this chunk's own bias_tiled from the prior "
         f"script's table): {core_resid.mean():.6f}")


if __name__ == "__main__":
    main()
