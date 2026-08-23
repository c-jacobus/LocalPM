"""Buffer-width ablation at res_super=512 (this session, following the direct single-chunk test in
`diagnose_chunk_edge_profile_widebuf.py`: widening chunk (0,1,0)'s own buffer from 100->150 Mpc/h
cut its core-region mean bias by ~58x, 0.003618->0.000062 -- far better than the (unreliable, noise
-fit) analytic extrapolation predicted. This reruns the FULL 8-chunk assembly at the wider buffer
to get the real, decisive k-binned statistic (`max|amp_ratio-1| k<0.1`) for comparison against the
buf=100 baseline (0.09069).

Monkey-patches `mcrs.B_MPC` (a module-level global `run_config` reads at call time, same verified
pattern as `bwt.RES_SUPER` etc. elsewhere this session) -- does not touch multi_chunk_resolution_
scan.py itself. Uses tag "512_seed1_buf{N}" for run_config's OWN per-chunk caching (fresh, since
that cache is keyed only by tag and would otherwise silently reuse the buf=100 chunk results);
ic/mono caches copied byte-identical from "512_seed1" first (same seed/physics, only the buffer
width changes) so only the 8 chunks need fresh computation.

`chunk_size_local` uses the simple n_chunks=res_local convention (always an exact divisor of
res_local^3, verified in the single-chunk test already run) rather than hunting for prime-factor-
based divisors as earlier ablations did -- one less thing to get wrong when res_local changes with
buffer width.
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
    buf_mpc = float(sys.argv[2]) if len(sys.argv) > 2 else 150.0
    bwt.SEED = seed
    tag = f"512_seed{seed}_buf{int(buf_mpc)}"

    dx = mcrs.BOXSIZE_TARGET / 512
    buf_cells = int(round(buf_mpc / dx))
    res_local = RES_SUB_CORE_512 + 2 * buf_cells
    chunk_size_local = res_local ** 2
    print(f"=== buf_mpc={buf_mpc}  buf_cells={buf_cells}  res_local={res_local}  "
         f"chunk_size_local={chunk_size_local} ===")

    mcrs.B_MPC = buf_mpc
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=chunk_size_local, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True)
    print(f"\n=== seed {seed} (tag={tag}, buf_mpc={buf_mpc}) result ===")
    print(result)
    print(f"\n=== compare: max|amp_ratio-1| k<0.1 at buf=100 baseline was 0.090685 ===")


if __name__ == "__main__":
    main()
