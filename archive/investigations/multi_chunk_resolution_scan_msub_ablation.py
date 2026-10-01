"""Substep-count ablation for the res_super=512 low-k P(k) anomaly (this session, continuing
RESULTS.md's twenty-second/twenty-third sessions): the current leading candidate, after ruling out
bad LPT/ghost inheritance and `_project_zero_mode`'s local-mean subtraction, is that the CFL-set
field-substep count per BullFrog step (`buffer_width_test.subcycle_for_step`, set purely from the
LOCAL grid CFL condition) may not be enough for the 2LPT-ghost boundary's own low-k information to
fully relax into the chunk's interior WITHIN THE SAME FIXED ELAPSED TIME -- k_F(super)'s wavelength
equals the full box, larger than any chunk, so that mode's accuracy is bounded by boundary-driven
relaxation alone.

`m_substep_multiplier` (this session, `checkpointed_multi_chunk.py`) multiplies the substep count
m and divides deta by the SAME factor, holding the total elapsed conformal time per BullFrog step
EXACTLY fixed -- this tests NUMERICAL-DISCRETIZATION convergence at fixed physical duration (does
finer time resolution change the answer), not "more physical relaxation time" (which would need a
different, schedule-changing experiment). Reuses the cached IC/monolithic reference (identical
seed/physics, only per-chunk field-solve discretization changes) under tag "512_seed1_m2sub".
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
    multiplier = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    bwt.SEED = seed
    tag = f"512_seed{seed}_m{multiplier}sub"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, m_substep_multiplier=multiplier)
    print(f"\n=== seed {seed} (tag={tag}, m_substep_multiplier={multiplier}) result ===")
    print(result)


if __name__ == "__main__":
    main()
