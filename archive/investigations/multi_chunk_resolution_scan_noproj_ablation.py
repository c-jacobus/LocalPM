"""Zero-mode-projection ablation for the res_super=512 low-k P(k) anomaly (this session,
continuing RESULTS.md's twenty-second/twenty-third sessions -- user question: "search for the
cause of the massive spike in P(k); perhaps the per-chunk average density...has to be set
non-uniformly? Can we be sure we are properly inheriting the ICs from LPT?").

Diagnosis so far (see `diagnose_2lpt_fundamental_mode.py`, `diagnose_block_bias_power.py`,
`diagnose_chunk_mean_bias.py`): bare 2LPT matches the true field almost exactly at k_F
(1-r(k)~2e-6, P_ratio~0.998) -- the LPT inheritance itself is fine, ruling out bad ghost/boundary
data. A per-chunk CONSTANT-offset model only explains ~6% of the actual low-k residual power --
ruling out a simple "each chunk is missing a uniform shift" story. The dominant effect is a
COHERENT gain-type error (large residual/mono cross-term, not incoherent noise) -- consistent with
`checkpointed_multi_chunk.py`'s per-chunk zero-mode projection (`delta_res -= mean(delta_res)` on
this chunk's own FULL local density, not a 2LPT residual) modifying the elliptic problem's SOURCE
while its boundary (ghost) values stay correct, which generically relaxes to a smoothly-wrong
interior solution rather than a simple missing constant.

This script reruns the SAME seed=1 config with `apply_zero_mode_projection=False` (this session's
new ablation flag in `checkpointed_multi_chunk.py`) under tag "512_seed1_noproj", to test directly
whether the anomaly shrinks. Reuses the cached IC/monolithic-reference files (copied from
"512_seed1" -- identical seed/physics, the ablation only affects per-chunk dynamics) so only the 8
chunks need fresh computation.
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
    bwt.SEED = seed
    tag = f"512_seed{seed}_noproj"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, apply_zero_mode_projection=False)
    print(f"\n=== seed {seed} (tag={tag}, apply_zero_mode_projection=False) result ===")
    print(result)


if __name__ == "__main__":
    main()
