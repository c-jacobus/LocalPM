"""Speed test for the `precomputed_ghost_tag` optimization (this session, chasing the user's
~30s/chunk target at res_super=512): reruns the full 8-chunk assembly at a given buffer width with
the shared/cached 2LPT ghost history instead of each chunk redundantly recomputing it. Accuracy is
mathematically unchanged (verified to ~1e-16 relative in `verify_precomputed_ghost_tag.py`) -- this
script exists purely to measure the resulting per-chunk wall time under a FRESH tag (so timings
reflect real computation, not cache hits).
"""
import sys
from functools import partial

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from run_no_split_chunked import run_no_split_chunked

CHUNK_SIZE_512 = 512 ** 3 // 32
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32
RES_SUB_CORE_512 = 256


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    buf_mpc = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
    use_ghost_cache = (sys.argv[3] != "control") if len(sys.argv) > 3 else True
    suffix = "" if use_ghost_cache else "_control"
    bwt.SEED = seed
    # tag MUST vary with buf_mpc: run_config's own per-chunk cache is keyed only by tag, so reusing
    # the same tag across different buffer widths would silently load a STALE, wrong-buffer-width
    # chunk cache instead of computing fresh (caught directly this session -- a buf=150 run
    # accidentally reused buf=100's cached chunks under the same tag).
    tag = f"512_seed{seed}_speedtest_buf{int(buf_mpc)}{suffix}"
    ghost_tag = f"512_seed{seed}_speedtest_buf{int(buf_mpc)}_ghost" if use_ghost_cache else None

    dx = mcrs.BOXSIZE_TARGET / 512
    buf_cells = int(round(buf_mpc / dx))
    res_local = RES_SUB_CORE_512 + 2 * buf_cells
    chunk_size_local = res_local ** 2
    print(f"=== buf_mpc={buf_mpc}  buf_cells={buf_cells}  res_local={res_local}  "
         f"chunk_size_local={chunk_size_local}  use_ghost_cache={use_ghost_cache} ===")

    mcrs.B_MPC = buf_mpc
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=chunk_size_local, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, precomputed_ghost_tag=ghost_tag)
    print(f"\n=== seed {seed} (tag={tag}, buf_mpc={buf_mpc}, precomputed_ghost_tag={ghost_tag}) "
         f"result ===")
    print(result)


if __name__ == "__main__":
    main()
