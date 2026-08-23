"""Tidal-tensor-correction test for the res_super=512 low-k P(k) anomaly (this session,
continuing the twenty-fourth session's synthesis: neither field-solver numerical accuracy nor
relaxation time closes the gap between the tiled reconstruction and the true monolithic field at
k_F, even though bare 2LPT alone matches the true field almost exactly there -- pointing at the
chunk's own interior source, not the field solve, as the remaining suspect). Tests the user's own
proposed fix directly: inject the LARGE-SCALE tidal field (second derivative of the smoothed 2LPT
potential at the chunk's own center) as an explicit, additional acceleration on every particle,
linear in its own offset from the chunk center -- the standard "separate universe"/zoom-simulation
tidal-injection term, applied here via the new `tidal_smoothing_scale` parameter in
`checkpointed_multi_chunk.py`.

`tidal_smoothing_scale=500.0` (Mpc/h) matches L_core (the chunk's own core width) -- smoothing at
this scale should suppress the chunk's own local self-gravity contribution to the 2LPT potential's
curvature (already handled by the interior dynamics) while retaining genuinely super-chunk-scale
tidal content.
"""
import sys
from functools import partial

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from run_no_split_chunked import run_no_split_chunked

CHUNK_SIZE_512 = 512 ** 3 // 32
RES_LOCAL_512 = 256 + 2 * 51
CHUNK_SIZE_LOCAL_512 = RES_LOCAL_512 ** 3 // 179
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    r_smooth = float(sys.argv[2]) if len(sys.argv) > 2 else 500.0
    bwt.SEED = seed
    tag = f"512_seed{seed}_tidal"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, tidal_smoothing_scale=r_smooth)
    print(f"\n=== seed {seed} (tag={tag}, tidal_smoothing_scale={r_smooth}) result ===")
    print(result)


if __name__ == "__main__":
    main()
