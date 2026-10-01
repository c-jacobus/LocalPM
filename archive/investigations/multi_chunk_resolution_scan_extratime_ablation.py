"""Genuine-extra-relaxation-time ablation for the res_super=512 low-k P(k) anomaly (this session,
continuing the twenty-third/twenty-fourth sessions' root-cause chase). The `m_substep_multiplier`
convergence series (1/2/4/8/16x, holding elapsed time per BullFrog step FIXED) showed the anomaly
asymptotes to a nonzero floor (Richardson-extrapolated: ~97% of the original deviation is a
structural floor, only ~3% is genuine numerical-discretization error) -- ruling OUT insufficient
substep-count-at-fixed-duration as the dominant mechanism.

This tests the natural next candidate directly: does the field, given the SAME correct interior
source and boundary ghosts, relax to a DIFFERENT (more converged) state if given genuinely MORE
elapsed relaxation time (not just finer discretization of the same time)? `m_extra_time_multiplier`
(this session, `checkpointed_multi_chunk.py`) scales the substep count WITHOUT scaling deta down,
deliberately desynchronizing the field's own elapsed time from the particle kick's real D/a
schedule -- an explicit diagnostic, not a physically consistent alternative dynamics. If the anomaly
shrinks further under this ablation (beyond what m_substep_multiplier's own floor already reached),
that confirms genuine relaxation-time insufficiency. If not (the floor persists unchanged), the
field solver's own relaxation (given correct inputs) is NOT the bottleneck -- pointing instead
toward the interior source `delta_actual` itself (the chunk's own local N-body particles) already
being wrong at the largest scales, independent of how well the field equation is solved.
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
    multiplier = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    bwt.SEED = seed
    tag = f"512_seed{seed}_extratime{multiplier}x"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, m_extra_time_multiplier=multiplier)
    print(f"\n=== seed {seed} (tag={tag}, m_extra_time_multiplier={multiplier}) result ===")
    print(result)


if __name__ == "__main__":
    main()
