"""Oracle-ghosts test for the res_super=512 low-k P(k) anomaly (this session, continuing the
twenty-fourth session's tidal-tensor result). The tidal-injection test showed the boundary
CONDITION mechanism is sound (a linear/uniform external field is an exact solution of the discrete
Laplacian, so a correctly-valued Dirichlet boundary already transmits it exactly given enough
relaxation) -- refining, not refuting, the "missing large-scale information" idea: the real
suspect is the boundary VALUES themselves, i.e. whether `phi_2lpt_full` (an FFT-Poisson solve of
the ANALYTIC 2LPT-predicted density) is accurate enough at the SPECIFIC ghost-face pixel locations
used, as distinct from its already-verified ensemble/power-spectrum-level agreement with the truth
at k_F (`diagnose_2lpt_fundamental_mode.py`).

This test substitutes the TRUE monolithic reference's own potential (cached per-step by
`build_oracle_phi_history.py` via `monolithic_phi_history.build_and_cache_phi_true_history`,
tag="512_seed1") for the ghost SOURCE, via the new `oracle_phi_tag` parameter in
`checkpointed_multi_chunk.py` -- isolating boundary-VALUE accuracy from everything else already
tested this session (numerics, relaxation time, explicit tidal injection). Diagnostic upper bound
only: a real tiled simulation has no access to the monolithic reference.

Uses tag "512_seed1_oracle" for `run_config`'s OWN per-chunk caching (distinct from "512_seed1",
whose chunk_*.npy files are the BASELINE 2LPT-ghost result and must not be silently reused here) --
`ic_512_seed1_oracle.npz`/`mono_512_seed1_oracle.npy` were copied from "512_seed1" byte-identical
(same seed/physics, only the ghost source differs) so only the 8 chunks need fresh computation.
`oracle_phi_tag="512_seed1"` (NOT "_oracle") since that's the tag `build_oracle_phi_history.py`
cached the phi_true snapshots under.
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
    tag = f"512_seed{seed}_oracle"
    bwt.driver.run_no_split = partial(run_no_split_chunked, chunk_size=CHUNK_SIZE_512)
    result = mcrs.run_config(512, mcrs.BOXSIZE_TARGET, tag=tag, free_ic_during_mono=True,
                             chunk_size_local=CHUNK_SIZE_LOCAL_512, chunk_size_full=CHUNK_SIZE_FULL_512,
                             free_ic_during_chunks=True, oracle_phi_tag=f"512_seed{seed}")
    print(f"\n=== seed {seed} (tag={tag}, oracle_phi_tag=512_seed{seed}) result ===")
    print(result)


if __name__ == "__main__":
    main()
