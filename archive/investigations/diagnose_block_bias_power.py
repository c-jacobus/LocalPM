"""Direct test: does a PURE per-octant constant-offset ("block bias") field -- built entirely
from each chunk's own measured mean residual (`diagnose_chunk_mean_bias.py`) -- account for the
actual low-k P(k) excess in the real assembled-vs-monolithic residual? If the block-bias field's
own power at k_F matches the real residual's power there closely, the per-chunk mean-discarding
mechanism (`_project_zero_mode` applied to each open chunk's own local `delta_actual`) is
SUFFICIENT to explain the anomaly. If not, something with more spatial structure than a per-chunk
constant shift is also contributing.

Pure CPU post-processing of already-cached arrays -- no GPU needed.
"""
import sys

import numpy as onp

import multi_chunk_resolution_scan as mcrs
from multi_chunk_resolution_scan import chunk_bounds, N_CHUNKS_PER_AXIS, BOXSIZE_TARGET
from hyppm import diagnostics
import jax.numpy as jnp


def load_fields(tag, res_super):
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    delta_mono = onp.load(mcrs.CACHE_DIR / f"mono_{tag}.npy")
    assembled = onp.zeros((res_super,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                delta_c_core = onp.load(mcrs.CACHE_DIR / f"chunk_{tag}_{ix}{iy}{iz}.npy")
                assembled[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = delta_c_core
    return assembled, delta_mono


def main(tag, res_super):
    res_sub_core = res_super // N_CHUNKS_PER_AXIS
    assembled, delta_mono = load_fields(tag, res_super)
    residual = assembled - delta_mono

    block_bias = onp.zeros((res_super,) * 3)
    for ix in range(N_CHUNKS_PER_AXIS):
        for iy in range(N_CHUNKS_PER_AXIS):
            for iz in range(N_CHUNKS_PER_AXIS):
                lo_x, hi_x, lo_y, hi_y, lo_z, hi_z = chunk_bounds(res_sub_core, ix, iy, iz)
                block_bias[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z] = onp.mean(residual[lo_x:hi_x, lo_y:hi_y, lo_z:hi_z])

    k_r, p_resid, n_r = diagnostics.power_spectrum(jnp.asarray(residual), BOXSIZE_TARGET, n_bins=None)
    k_b, p_block, n_b = diagnostics.power_spectrum(jnp.asarray(block_bias), BOXSIZE_TARGET, n_bins=None)
    _, p_mono, _ = diagnostics.power_spectrum(jnp.asarray(delta_mono), BOXSIZE_TARGET, n_bins=None)

    k_r, p_resid, n_r = onp.asarray(k_r), onp.asarray(p_resid), onp.asarray(n_r)
    p_block = onp.asarray(p_block)
    p_mono = onp.asarray(p_mono)

    valid = n_r > 0
    lowest = int(onp.argmax(valid))
    print(f"tag={tag}  lowest k={k_r[lowest]:.5f}  n_modes={n_r[lowest]}")
    print(f"  P_residual(k_lowest)   = {p_resid[lowest]:.6e}")
    print(f"  P_block_bias(k_lowest) = {p_block[lowest]:.6e}")
    print(f"  P_mono(k_lowest)       = {p_mono[lowest]:.6e}")
    print(f"  fraction of residual power explained by block-bias alone: "
         f"{p_block[lowest] / p_resid[lowest]:.4f}")
    print(f"  implied P_ratio excess from block-bias alone: "
         f"{p_block[lowest] / p_mono[lowest]:.4f}  (vs actual P_resid/P_mono = "
         f"{p_resid[lowest] / p_mono[lowest]:.4f})")

    # also show next few k bins for context
    print("\n  k        n_modes  P_resid       P_block       P_mono        block/resid")
    for i in range(lowest, min(lowest + 6, len(k_r))):
        if n_r[i] == 0:
            continue
        print(f"  {k_r[i]:.5f}  {n_r[i]:>6}  {p_resid[i]:.4e}  {p_block[i]:.4e}  {p_mono[i]:.4e}  "
             f"{p_block[i]/p_resid[i] if p_resid[i]>0 else float('nan'):.4f}")


if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else "512_seed1"
    res_super = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    main(tag, res_super)
