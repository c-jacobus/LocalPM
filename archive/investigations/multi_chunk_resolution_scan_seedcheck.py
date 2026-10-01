"""Seed-variance check for the res_super=512 multi-chunk tiling anomaly (RESULTS.md, twenty-second
session). At 512, the k<0.1-binned headline stat (max|amp_ratio-1|) spiked ~46x above the 256-case
value, but full-range r(k)/P(k) visualization localized this to a SINGLE, isolated low-k
(near-fundamental) amplitude outlier, not a broad science-band systematic. Leading (unconfirmed)
explanation: sample variance -- the lowest k shell has very few independent modes, and "same
SEED=0" across different RES_SUPER does NOT guarantee the same large-scale Fourier phases, since
`with_ics(white_noise_space="real", seed=0)` draws a real-space white-noise array sized to the
grid's own resolution. 128/256/512 are therefore three INDEPENDENT realizations of the largest-
scale modes, not the same structure sampled finer. This was explicitly flagged as needing a second
seed at 512 to confirm -- that is what this script runs.

Thin driver around `multi_chunk_resolution_scan.run_config`, reused UNMODIFIED (not duplicated):
that function already resolves `RES_SUPER`/`BOXSIZE_SUPER`/etc. as bare module globals on
`buffer_width_test` at call time (verified in the twenty-second session), so patching
`buffer_width_test.SEED` before calling it is the same safe mechanism already relied on for every
other scanned parameter -- not a new pattern. Uses a seed-tagged `tag` so results and the on-disk
IC/monolithic/chunk caches never collide with the committed seed=0 tag="512" run.

This node's 40GB A100s cannot run the plain `driver.run_no_split` monolithic reference at
res_super=512 (134M particles) -- reproducibly OOMs inside DISCO-DJ's own scatter/gather, confirmed
genuine (not allocator fragmentation) across three different XLA allocator configs, and this
cluster has no larger single-GPU option (unlike the original twenty-second-session wall, which was
eventually solved with an 80GB H100 elsewhere -- not available here). Since using multiple GPUs to
shard ONE computation would violate this project's "no multi-GPU" non-negotiable, the fix instead
uses `run_no_split_chunked.run_no_split_chunked` (this session, verified against the un-chunked
reference to ~1e-15 relative in `verify_run_no_split_chunked.py`) via a call-time monkeypatch of
`buffer_width_test.driver.run_no_split` -- same "resolved at call time" mechanism already relied on
for RES_SUPER/SEED above, scoped to this one process.

The 8 CHUNKS have their own, separate memory wall (`checkpointed_multi_chunk.py` does NOT go
through `driver.run_no_split` -- confirmed by reading its source, it reimplements its own
scatter/gather calls directly): its per-step full-superbox ghost scatter (134M particles) was
previously unchunked, and re-reshaped grad_phi_ini_grid/grad_inv_mu2_grid fresh on every one of the
6 BullFrog steps -- fixed directly in that file this session (see its own docstring), verified
against its independent non-checkpointed sibling in `verify_checkpointed_chunked_edit.py`.
"""
import sys
from functools import partial

import buffer_width_test as bwt
import multi_chunk_resolution_scan as mcrs
from run_no_split_chunked import run_no_split_chunked

# 512^3 = 2^27 exactly; DISCO-DJ's chunk_size implementation requires n_part_tot to be evenly
# divisible by n_chunks=ceil(n_part_tot/chunk_size) (discovered in verify_run_no_split_chunked.py),
# so use a power-of-2 chunk count -- 32 chunks of ~4.2M particles each for the monolithic reference.
CHUNK_SIZE_512 = 512 ** 3 // 32

# Per-chunk scale (res_sub_core=256, buf_cells=51 at this config -> res_local=358): n_part_local =
# 358^3 = 2^3 * 179^3, sharing no large common divisor with 512^3=2^27 -- 179 chunks (a clean
# divisor) gives ~256k particles/chunk, ample reduction from 45.9M.
RES_LOCAL_512 = 256 + 2 * 51
CHUNK_SIZE_LOCAL_512 = RES_LOCAL_512 ** 3 // 179
CHUNK_SIZE_FULL_512 = 512 ** 3 // 32


def main():
    seed = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    bwt.SEED = seed
    tag = f"512_seed{seed}"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True)
    print(f"\n=== seed {seed} (tag={tag}) result ===")
    print(result)


if __name__ == "__main__":
    main()
