"""Runs one sub-chunk of the REAL-PHASE Abacus tiled comparison -- per direct user instruction,
following the `lowk_cosmic_variance_control.py` finding that comparing our own independently-drawn
Gaussian IC against Abacus's real box conflates cosmic variance with genuine model accuracy at low
k. Reuses `abacus_tiled_subchunk.run_subchunk` UNMODIFIED, monkey-patching its IC source and cache
directory to `abacus_tiled_extract_realphase` -- the SAME verified-safe pattern
`abacus_chunked_highres_compare.py` already uses for `buffer_width_test`'s own globals.

Usage: python run_abacus_tiled_chunk_realphase.py <ix> <iy> [iz] [shell_width] [out_tag]
"""
import sys

import abacus_tiled_subchunk as ats
import abacus_tiled_extract_realphase as realphase

ats.build_and_cache_super_box_ic = realphase.build_and_cache_super_box_ic
ats.build_and_cache_ghost_super_box_ic = realphase.build_and_cache_ghost_super_box_ic
ats.CACHE_DIR = realphase.CACHE_DIR
# module constants (RES_SUPER, RES_SUPER_GHOST, RES_SUB_CHUNK, OFFSET, BUF_CELLS, DX, A_INI,
# BOXSIZE_SUPER) are unchanged in VALUE between abacus_tiled_extract and abacus_tiled_extract_
# realphase (verified: both define the identical RES_SUPER=1024/BOXSIZE_SUPER=2000/etc geometry),
# so ats's own already-imported copies of those names need no patching.

if __name__ == "__main__":
    ix, iy = int(sys.argv[1]), int(sys.argv[2])
    iz = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    shell_width = int(sys.argv[4]) if len(sys.argv) > 4 else ats.SHELL_WIDTH
    out_tag = sys.argv[5] if len(sys.argv) > 5 else None
    ats.run_subchunk(ix, iy, iz, out_tag=out_tag, force=True, shell_width=shell_width)
